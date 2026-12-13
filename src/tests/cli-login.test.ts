import { chmod, mkdtemp, rm, writeFile } from "node:fs/promises";
import * as os from "node:os";
import * as path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { RequestError } from "@agentclientprotocol/sdk/unstable";
import { cliLoginMethod, cliLoginMethods, runCliLogin, type CliLoginPerson } from "../cli-login.js";

/** A stand-in for `claude auth login`: it prints the page, then reads the code. */
const FAKE_CLI = `#!/bin/sh
echo "Opening browser to sign in…"
echo "If the browser didn't open, visit:"
echo "https://claude.ai/oauth/authorize?state=abc"
if [ "$FAKE_LOGIN" = "callback" ]; then sleep 0.3; echo "Login successful"; exit 0; fi
if [ "$FAKE_LOGIN" = "silent" ]; then sleep 5; fi
printf "Paste code here if prompted > "
read code
if [ "$code" = "good" ]; then echo "Login successful"; exit 0; fi
echo "Invalid code" >&2
exit 1
`;

describe("claude auth login run by the agent", () => {
  let directory: string;

  beforeEach(async () => {
    directory = await mkdtemp(path.join(os.tmpdir(), "cli-login-"));
    const cli = path.join(directory, "claude");
    await writeFile(cli, FAKE_CLI);
    await chmod(cli, 0o755);
    vi.stubEnv("CLAUDE_CODE_EXECUTABLE", cli);
  });

  afterEach(async () => {
    vi.unstubAllEnvs();
    await rm(directory, { recursive: true, force: true });
  });

  /** A person who gets the page and gives `code` (or declines, with `opens` false). */
  const person = (code: string | undefined, opens = true) => {
    const opened: string[] = [];
    let finished = 0;
    const answers: CliLoginPerson = {
      ask: async (url) => {
        opened.push(url);
        return opens ? code : undefined;
      },
      finished: () => finished++,
    };
    return { answers, opened, finished: () => finished };
  };

  const method = cliLoginMethod("claude-ai-code")!;

  it("offers a subscription login and a console login", () => {
    expect(cliLoginMethods().map((m) => m.id)).toEqual(["claude-ai-code", "console-code"]);
    expect(cliLoginMethod("claude-login")).toBeUndefined();
  });

  it("opens the page the CLI prints, gives it the code, and finishes", async () => {
    const asked = person("good");
    await runCliLogin(method, asked.answers, new AbortController().signal);
    expect(asked.opened).toEqual(["https://claude.ai/oauth/authorize?state=abc"]);
    expect(asked.finished()).toBe(1);
  });

  it("fails with what the CLI printed when the code is refused", async () => {
    const asked = person("wrong");
    const failure = await runCliLogin(method, asked.answers, new AbortController().signal).catch(
      (error: unknown) => error,
    );
    expect(failure).toBeInstanceOf(RequestError);
    expect((failure as Error).message).toMatch(
      /Signing in failed: claude auth login ended with 1.*Invalid code/,
    );
    expect(asked.finished()).toBe(0);
  });

  it("is cancelled when the person declines the page or the code", async () => {
    for (const asked of [person("good", false), person(undefined)]) {
      const failure = await runCliLogin(method, asked.answers, new AbortController().signal).catch(
        (error: unknown) => error,
      );
      expect((failure as Error).message).toMatch(/Signing in was cancelled/);
      expect(asked.finished()).toBe(0);
    }
  });

  it("finishes without a code when the CLI gets the login by itself", async () => {
    vi.stubEnv("FAKE_LOGIN", "callback");
    const asked = person(undefined);
    // The person is still on the page when the CLI is done: the code question is withdrawn.
    asked.answers.ask = (_url, signal) =>
      new Promise((resolve) => signal.addEventListener("abort", () => resolve(undefined)));
    await runCliLogin(method, asked.answers, new AbortController().signal);
    expect(asked.finished()).toBe(1);
  });

  it("stops the CLI when the request is cancelled", async () => {
    const stop = new AbortController();
    const asked = person(undefined);
    asked.answers.ask = (_url, signal) =>
      new Promise((resolve) => {
        signal.addEventListener("abort", () => resolve(undefined));
        stop.abort();
      });
    const failure = await runCliLogin(method, asked.answers, stop.signal).catch(
      (error: unknown) => error,
    );
    expect(failure).toBeInstanceOf(RequestError);
    expect(asked.finished()).toBe(0);
  });

  it("fails when the CLI prints no page in time", async () => {
    vi.stubEnv("FAKE_LOGIN", "silent");
    await writeFile(path.join(directory, "claude"), "#!/bin/sh\nsleep 5\n");
    const failure = await runCliLogin(
      method,
      person("good").answers,
      new AbortController().signal,
      { page: 200, finish: 200 },
    ).catch((error: unknown) => error);
    expect((failure as Error).message).toMatch(/no page to sign in on/);
  });
});
