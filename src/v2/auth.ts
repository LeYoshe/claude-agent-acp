/**
 * The connection's auth and LLM routing on the v2 core: `auth/status` and
 * `auth/status_update`, the `authStatus` extension (`_meta.authStatus` and
 * `_auth/status_update`), the gateway logins of `auth/login`, `auth/logout`,
 * and `providers/list|set|disable`.
 *
 * The state and its rules are the v1 core's (`AuthStatusReporter`,
 * `providers.ts`). The identity is read at the same moments as there: after
 * `initialize`, from each session's account, after a login or a logout, and at
 * the start of each prompt (see `auth-status.ts`).
 *
 * A gateway login routes the sessions started after it.
 * `providers/set`, `providers/disable`, and a logout that drops a provider or
 * a gateway login also route the live sessions: each one's query restarts at
 * its next turn boundary (see `restarts.ts`). The request answers once the
 * sessions at a turn boundary restarted, and does not wait for the busy ones.
 * A `providers/set` that keeps the env of the route and changes only the model
 * list restarts no session at a turn boundary: its running query takes the new
 * model list (`SessionRestarts.refreshModels`). These sessions restart
 * instead: a busy one, one whose restart or model list refresh still runs,
 * one whose refresh fails, and one whose setup has not answered yet.
 */
import { randomUUID } from "node:crypto";
import { RequestError } from "@agentclientprotocol/sdk/unstable";
import * as v2 from "@agentclientprotocol/sdk/experimental/v2/unstable";
import type { AccountInfo, ModelInfo } from "@anthropic-ai/claude-agent-sdk";
import type { AuthStatusKind } from "../auth-status.js";
import type { Logger } from "../logger.js";
import { terminalAuthMethods } from "../auth-methods.js";
import {
  AUTH_STATUS_UPDATE_METHOD,
  authStatusCapability,
  gatewayAuthStatus,
  notLoggedInAuthStatus,
} from "../auth-status.js";
import { AuthStatusReporter, cliLogout, type AuthStatusSettings } from "../auth-status-reporter.js";
import { clearContextWindowCache } from "../context-window.js";
import {
  createEnvForProvider,
  defaultProviderConfig,
  type GatewayAuthRequest,
  gatewayAuthMethods,
  gatewayRequestToProviderConfig,
  isGatewayAuthMethod,
  listProvidersResponse,
  PROVIDER_ID,
  type ProviderConfig,
  providerConfigFromSetRequest,
  type ProviderRouteSettings,
  providerRouteSettings,
  refreshesModelsInPlace,
  validatedGatewayAuthRequest,
  withListedModels,
} from "../providers.js";
import { routedModels } from "../model-list.js";
import { cliLoginMethod, cliLoginMethods, runCliLogin, type CliLoginMethod } from "../cli-login.js";
import { v2AuthMethod } from "./initialize.js";

/** The route of a session that starts now. */
export interface SessionRouting {
  /** Added to the query's env. Empty without a gateway login or a provider. */
  env: Record<string, string>;
  /**
   * The route as settings, for the query's `settings` option and for the
   * running session (see `providerRouteSettings` and `applyProviderRoute`).
   * Absent without a gateway login or a provider.
   */
  settings?: ProviderRouteSettings;
  /**
   * The models the session offers: those of the provider's model list or
   * listing among `models`. `beforeAllowlist` has the rows before an
   * `availableModels` allowlist, `undefined` without one (`sessionModelRows`).
   */
  models(models: ModelInfo[], beforeAllowlist: ModelInfo[] | undefined): ModelInfo[];
  /** Whether {@link models} narrows the models to a gateway's list. */
  narrowsModels: boolean;
  /**
   * The provider of `providers/set`, for a running session that takes its
   * new model list (`refreshedSessionModels`). Absent without one, also
   * under a gateway login.
   */
  provider?: ProviderConfig;
}

/** What the auth state tells the rest of the core. */
export interface AuthEvents {
  /**
   * The route of live sessions changed: resolves once the sessions at a turn
   * boundary restarted (see `SessionRestarts.reroute`).
   */
  routeChanged(): Promise<void>;
  /**
   * The provider kept its route and got another model list: resolves once
   * each live session took it, or once its restart ran or became due (see
   * `SessionRestarts.refreshModels`).
   */
  modelListChanged(): Promise<void>;
  /**
   * The traffic bills another account: the reported identity changed, or the
   * route changed. The quota snapshot is stale.
   */
  accountChanged(): void;
  /** An auth status probe read the identity `kind`. */
  probed(kind: AuthStatusKind): void;
}

export class V2Auth {
  private gatewayLogin?: GatewayAuthRequest;
  private provider?: ProviderConfig;
  /** Runs `providers/set` and `providers/disable` one at a time, in arrival order. */
  private providerUpdate: Promise<unknown> = Promise.resolve();
  /** How many of {@link providerUpdate} have not settled. */
  private providerUpdates = 0;
  /** The settings of each live session, for the probe at the start of its prompts. */
  private readonly sessionSettings = new Map<string, AuthStatusSettings>();
  private readonly status: AuthStatusReporter;
  /**
   * Counts the route changes that reached the live sessions: a new route,
   * which restarts them, and a new model list of the same route, which they
   * take in place. A session whose start read {@link routing} before one is
   * not live yet then, so it restarts once its setup answered (see
   * `SessionRestarts.track`).
   */
  private routeChanges = 0;
  /** Whether the client can show a page and ask for a code (see `cli-login.ts`). */
  private canAskCode = false;
  /** The login that runs the CLI, if one is under way: a new one replaces it. */
  private cliLogin?: AbortController;

  constructor(
    private readonly ctx: v2.AgentContext,
    private readonly logger: Logger,
    private readonly events: AuthEvents,
  ) {
    this.status = new AuthStatusReporter({
      push: (authStatus) => ctx.notify(AUTH_STATUS_UPDATE_METHOD, { authStatus }),
      pushAcp: (status) => ctx.notify(v2.methods.client.auth.statusUpdate, status),
      logger,
      gatewayLogin: () => this.gatewayLogin !== undefined,
      providerOverride: () => this.provider !== undefined,
      onProbe: (kind) => events.probed(kind),
      onAccountChange: () => events.accountChanged(),
    });
  }

  /**
   * The auth fields of the `initialize` response. It starts the probe, which
   * nothing waits for: its push goes out after the response.
   */
  initialize(capabilities: v2.ClientCapabilities | null | undefined): {
    authMethods: v2.AuthMethod[];
    auth: v2.AgentAuthCapabilities;
    _meta: { authStatus: Record<string, never> };
  } {
    void this.status.probe();
    this.canAskCode =
      capabilities?.elicitation?.url != null && capabilities?.elicitation?.form != null;
    return {
      authMethods: [
        // v2 advertises terminal logins only to a client with `auth.terminal`.
        ...(capabilities?.auth?.terminal != null
          ? terminalAuthMethods({ terminal: true, metaTerminal: false })
          : []),
        // Run by the agent: the client shows the page and asks for the code.
        ...(this.canAskCode
          ? cliLoginMethods().map(({ id, name, description }) => ({ id, name, description }))
          : []),
        // Only offered when the client advertises `auth._meta.gateway`.
        ...(capabilities?.auth?._meta?.gateway === true ? gatewayAuthMethods() : []),
      ].map(v2AuthMethod),
      // `auth/status` and `auth/status_update`.
      auth: { status: {} },
      // The `authStatus` marker: this agent pushes its identity.
      _meta: { authStatus: authStatusCapability() },
    };
  }

  /** `auth/status` (see `AuthStatusReporter.status`). */
  authStatus(): Promise<v2.AuthStatusResponse> {
    return this.status.status();
  }

  /**
   * `auth/login`: a gateway login, or one the agent runs with the CLI (it asks
   * the person for a page and a code). The terminal logins are the client's
   * to run.
   */
  async login(
    params: v2.LoginAuthRequest,
    requestId: v2.RequestId | null,
    signal: AbortSignal,
  ): Promise<v2.LoginAuthResponse> {
    const cli = cliLoginMethod(params.methodId);
    if (cli !== undefined) {
      if (!this.canAskCode) {
        throw RequestError.invalidParams(
          { methodId: params.methodId },
          `${params.methodId} needs a client that can show a page and ask for a code`,
        );
      }
      if (requestId === null) {
        throw RequestError.invalidRequest({}, "auth/login needs a request id to ask the person");
      }
      await this.loginWithCli(cli, requestId, signal);
      return {};
    }
    if (!isGatewayAuthMethod(params.methodId)) {
      const terminal = terminalAuthMethods({ terminal: true, metaTerminal: false });
      if (terminal.some((method) => method.id === params.methodId)) {
        throw RequestError.invalidParams(
          { methodId: params.methodId },
          `${params.methodId} is a terminal login: run it in a terminal, then retry the request`,
        );
      }
      throw RequestError.invalidParams(
        { methodId: params.methodId },
        `Unsupported authentication method: ${params.methodId}`,
      );
    }
    const request = validatedGatewayAuthRequest(params);
    if (!request) return {};
    this.gatewayLogin = request;
    // The gateway holds the credentials from here on. A probe that started
    // before this login is stale.
    this.status.changed();
    this.status.set(gatewayAuthStatus(gatewayRequestToProviderConfig(this.gatewayLogin)?.baseUrl));
    return {};
  }

  /**
   * Runs `claude auth login` for the person, whose page and code come through
   * elicitations of the `auth/login` request. A login that starts while one
   * runs replaces it, so the person can ask again for a page.
   */
  private async loginWithCli(
    method: CliLoginMethod,
    requestId: v2.RequestId,
    signal: AbortSignal,
  ): Promise<void> {
    this.cliLogin?.abort();
    const replaced = new AbortController();
    this.cliLogin = replaced;
    const elicitationId = randomUUID();
    const elicit = (request: Record<string, unknown>, cancellationSignal: AbortSignal) =>
      this.ctx.request(
        v2.methods.client.elicitation.create,
        { requestId, ...request } as v2.CreateElicitationRequest,
        { cancellationSignal, stopWaitingOnCancel: true },
      );
    try {
      await runCliLogin(
        method,
        {
          ask: async (url, asking) => {
            // Both at once, so the page can be copied and the code given
            // without opening it here. Declining one withdraws the other.
            const withdrawn = new AbortController();
            const both = AbortSignal.any([asking, withdrawn.signal]);
            let declined = false;
            const decline = () => {
              declined = true;
              withdrawn.abort();
            };
            const page = elicit(
              {
                mode: "url",
                elicitationId,
                url,
                message: `Sign in with ${method.name} on this page. It shows a code: copy it.`,
              },
              both,
            ).then((answer) => {
              if (answer.action !== "accept") decline();
            });
            const form = elicit(
              {
                mode: "form",
                message: "Paste the code the page showed.",
                requestedSchema: {
                  type: "object",
                  properties: { code: { type: "string", title: "Code" } },
                  required: ["code"],
                },
              },
              both,
            ).then((answer) => {
              const content = answer.action === "accept" ? answer.content : undefined;
              const code = (content as Record<string, unknown> | null | undefined)?.code;
              if (typeof code === "string" && code.trim() !== "") return code;
              decline();
              return undefined;
            });
            // A request withdrawn by `both` rejects: that is not a failure.
            const code = await form.catch((error: unknown) => {
              if (both.aborted) return undefined;
              throw error;
            });
            // The page is not waited for once the code is in: a client that
            // opened it elsewhere may never answer.
            withdrawn.abort();
            await page.catch((error: unknown) => {
              if (!both.aborted) throw error;
            });
            return declined ? undefined : code;
          },
          finished: () => {
            void this.ctx
              .notify(v2.methods.client.elicitation.complete, { elicitationId })
              .catch((error: unknown) => this.logger.error("elicitation/complete failed", error));
          },
        },
        AbortSignal.any([signal, replaced.signal]),
      );
    } finally {
      if (this.cliLogin === replaced) this.cliLogin = undefined;
    }
    // The CLI wrote the credentials: say who is signed in. A session needs no
    // restart, as after a plain CLI login.
    this.status.changed();
    if (!(await this.status.probe({ fresh: true }))) this.status.set(notLoggedInAuthStatus());
  }

  /**
   * `auth/logout`: drops the gateway login and the provider, runs `claude auth
   * logout`, and reports the identity that remains (an API key from the env
   * survives it).
   */
  async logout(): Promise<v2.LogoutAuthResponse> {
    // A `providers/set` that is still listing would set a provider too.
    const routed = this.overridesRoute() || this.providerUpdates > 0;
    this.gatewayLogin = undefined;
    this.status.changed();
    await this.updateProvider(async () => {
      this.provider = undefined;
    });
    // The windows learned under this login must not seed sessions under the next.
    clearContextWindowCache();
    try {
      await cliLogout();
    } finally {
      // The live sessions leave the dropped route, also when the CLI logout
      // failed. A plain CLI login needs no restart: the running CLI picks up
      // the logout by itself.
      if (routed) await this.rerouted();
    }
    // The read starts after the credentials were cleared, so it does not join
    // a probe in flight. If it cannot read them, the logout still happened.
    if (!(await this.status.probe({ fresh: true }))) {
      this.status.set(notLoggedInAuthStatus());
    }
    return {};
  }

  listProviders(): v2.ListProvidersResponse {
    return listProvidersResponse(this.provider ?? defaultProviderConfig(this.gatewayLogin));
  }

  async setProvider(params: v2.SetProviderRequest): Promise<v2.SetProviderResponse> {
    const config = providerConfigFromSetRequest(params);
    let inPlace = false;
    await this.updateProvider(async () => {
      const previous = this.provider;
      this.provider = await withListedModels(config, previous, this.logger);
      inPlace = refreshesModelsInPlace(previous, this.provider);
    });
    if (inPlace) {
      // A session that is still starting read the previous model list: it
      // restarts once its setup answered (see `SessionRestarts.track`).
      this.routeChanges++;
      await this.events.modelListChanged();
    } else {
      await this.rerouted();
    }
    return {};
  }

  async disableProvider(params: v2.DisableProviderRequest): Promise<v2.DisableProviderResponse> {
    // An unknown provider: idempotent success.
    if (params.providerId === PROVIDER_ID) {
      await this.updateProvider(async () => {
        this.provider = undefined;
      });
      await this.rerouted();
    }
    return {};
  }

  /** Whether a provider or a gateway login routes the traffic, rather than the CLI's own login. */
  overridesRoute(): boolean {
    return (this.provider ?? gatewayRequestToProviderConfig(this.gatewayLogin)) != null;
  }

  /** The number of route changes so far: read it right before {@link routing}. */
  get routeGeneration(): number {
    return this.routeChanges;
  }

  /** The route changed: restarts the live sessions (see `SessionRestarts.reroute`). */
  private rerouted(): Promise<void> {
    // In the same call as the reroute's look at the live sessions: a session
    // either is among them or sees the new count when it is tracked.
    this.routeChanges++;
    this.events.accountChanged();
    return this.events.routeChanged();
  }

  /** Settles once the provider changes that came so far have applied. */
  async routeSettled(): Promise<void> {
    await this.providerUpdate.catch(() => undefined);
  }

  /**
   * The route of a session that starts now: the provider, else the gateway
   * login.
   */
  routing(): SessionRouting {
    const config = this.provider ?? gatewayRequestToProviderConfig(this.gatewayLogin);
    const providerEnv = createEnvForProvider(config);
    return {
      env: providerEnv,
      ...(config ? { settings: providerRouteSettings(providerEnv, config) } : {}),
      ...(this.provider ? { provider: this.provider } : {}),
      models: (models, beforeAllowlist) =>
        routedModels(config, models, this.logger, beforeAllowlist),
      narrowsModels: config?.listedModels !== undefined,
    };
  }

  /**
   * A session starts under `settings`: probes run in them from now on. Call
   * the result with the session's account once Claude Code reports it. It
   * reports nothing when a login or a logout came in between.
   */
  sessionStarting(
    settings: AuthStatusSettings,
  ): (sessionId: string, account: AccountInfo | undefined) => void {
    this.status.useSettings(settings);
    const epoch = this.status.epoch;
    return (sessionId, account) => {
      this.sessionSettings.set(sessionId, settings);
      if (epoch === this.status.epoch) {
        this.status.publishSessionAccount(account, settings.getApiKeyHelper());
      }
    };
  }

  /**
   * A prompt of `sessionId` starts: reads the identity again, without waiting.
   * This finds a login or a logout done in another terminal.
   */
  promptStarted(sessionId: string): void {
    const settings = this.sessionSettings.get(sessionId);
    if (settings) this.status.useSettings(settings);
    void this.status.probe();
  }

  /** Reports the account that the query of `sessionId` cached, as the identity. */
  publishAccount(sessionId: string, account: AccountInfo): void {
    this.status.publishSessionAccount(
      account,
      this.sessionSettings.get(sessionId)?.getApiKeyHelper(),
    );
  }

  sessionEnded(sessionId: string): void {
    this.sessionSettings.delete(sessionId);
  }

  private updateProvider(update: () => Promise<void>): Promise<void> {
    const next = this.providerUpdate.catch(() => undefined).then(update);
    this.providerUpdate = next;
    this.providerUpdates++;
    const settled = () => {
      this.providerUpdates--;
    };
    next.then(settled, settled);
    return next;
  }
}
