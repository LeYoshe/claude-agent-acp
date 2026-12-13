import { spawn } from "node:child_process";
import { RequestError } from "@agentclientprotocol/sdk/unstable";
import { claudeCliPath } from "./claude-cli.js";
import { shouldHideClaudeAuth } from "./hide-claude-auth.js";

/**
 * The logins that the agent runs itself, for a client that cannot run a
 * terminal: `claude auth login` with its input and output over pipes.
 *
 * The CLI prints the page to open, then reads the code that the page shows
 * (`Paste code here if prompted >`). A login the CLI finishes without a code,
 * because the browser reached its localhost callback, ends the same way.
 *
 * The client opens the page and gives the code back, so the machine of the
 * agent needs no browser: the CLI runs with `NO_BROWSER` set and never tries
 * to open one.
 */
export interface CliLoginMethod {
  readonly id: string;
  readonly name: string;
  readonly description: string;
  /** The `claude auth login` flag that picks the account type. */
  readonly flag: string;
}

const CLI_LOGIN_METHODS: readonly CliLoginMethod[] = [
  {
    id: "claude-ai-code",
    name: "Claude subscription",
    description: "Sign in on claude.ai, then give the code the page shows",
    flag: "--claudeai",
  },
  {
    id: "console-code",
    name: "Anthropic Console",
    description:
      "Sign in on the Anthropic Console (API usage billing), then give the code the page shows",
    flag: "--console",
  },
];

/** The logins offered to a client that can show a page and ask for a code. */
export function cliLoginMethods(): CliLoginMethod[] {
  return CLI_LOGIN_METHODS.filter(
    (method) => method.flag !== "--claudeai" || !shouldHideClaudeAuth(),
  );
}

/** The login `id` names, if it is one that the agent runs. */
export function cliLoginMethod(id: string): CliLoginMethod | undefined {
  return cliLoginMethods().find((method) => method.id === id);
}

/** What the login needs of the person, which the client answers. */
export interface CliLoginPerson {
  /**
   * Asks the person to sign in on `url` and for the code the page shows, both
   * at once: the page can be opened or only copied, and the code comes when
   * the person has it. Resolves with the code, and with undefined when the
   * person declines or cancels either. Aborting `signal` withdraws both.
   */
  ask(url: string, signal: AbortSignal): Promise<string | undefined>;
  /** The CLI finished: the questions that are still open can go. */
  finished(): void;
}

/** How long the CLI has to print its page, and to finish once it has the code. */
export const CLI_LOGIN_TIMEOUTS = { page: 30_000, finish: 60_000 };

const PAGE = /https?:\/\/\S+/;

/**
 * Runs the login to its end. Resolves when the CLI exits with status 0, and
 * throws with what the CLI printed when it fails or the person cancels.
 * Aborting `signal` stops the CLI.
 */
export async function runCliLogin(
  method: CliLoginMethod,
  person: CliLoginPerson,
  signal: AbortSignal,
  timeouts = CLI_LOGIN_TIMEOUTS,
): Promise<void> {
  const child = spawn(await claudeCliPath(), ["auth", "login", method.flag], {
    stdio: ["pipe", "pipe", "pipe"],
    env: { ...process.env, NO_BROWSER: "1" },
  });
  let output = "";
  let page: string | undefined;
  let seen: (url: string) => void = () => {};
  const pageSeen = new Promise<string>((resolve) => (seen = resolve));
  const read = (chunk: Buffer) => {
    output += chunk.toString();
    page ??= PAGE.exec(output)?.[0];
    if (page !== undefined) seen(page);
  };
  child.stdout.on("data", read);
  child.stderr.on("data", read);
  // The stream of a child that exited can still raise EPIPE on a late write.
  child.stdin.on("error", () => {});
  const closed = new Promise<number | null>((resolve, reject) => {
    child.once("error", (error) =>
      reject(failed(`the Claude CLI did not start (${error.message})`)),
    );
    child.once("close", (status) => resolve(status));
  });
  // The questions to the person end with the CLI, or with the request.
  const asking = new AbortController();
  const stop = () => {
    child.kill();
    asking.abort();
  };
  signal.addEventListener("abort", stop, { once: true });
  void closed.then(
    () => asking.abort(),
    () => asking.abort(),
  );
  const failed = (reason: string) => {
    const detail = output.trim();
    return RequestError.internalError(
      { output: detail || undefined },
      `Signing in failed: ${reason}${detail ? `: ${detail.split("\n").slice(-3).join(" ")}` : ""}`,
    );
  };
  let timer: ReturnType<typeof setTimeout> | undefined;
  const within = (ms: number, reason: string) =>
    new Promise<never>((_, reject) => {
      clearTimeout(timer);
      timer = setTimeout(() => reject(failed(reason)), ms);
    });
  try {
    const url = await Promise.race([
      pageSeen,
      closed,
      within(timeouts.page, "no page to sign in on"),
    ]);
    if (typeof url === "string") {
      const code = await person.ask(url, asking.signal);
      if (code === undefined && !asking.signal.aborted) {
        throw RequestError.requestCancelled({}, "Signing in was cancelled");
      }
      if (code !== undefined && !asking.signal.aborted) child.stdin.write(`${code.trim()}\n`);
    }
    const status = await Promise.race([
      closed,
      within(timeouts.finish, "the sign-in did not finish"),
    ]);
    if (status !== 0) throw failed(`claude auth login ended with ${status ?? "a signal"}`);
    person.finished();
  } finally {
    clearTimeout(timer);
    signal.removeEventListener("abort", stop);
    child.kill();
  }
}
