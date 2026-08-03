import type { AgentTool } from "@earendil-works/pi-agent-core";
import { fauxAssistantMessage, fauxToolCall } from "@earendil-works/pi-ai";
import { Type } from "typebox";
import { afterEach, describe, expect, it } from "vitest";
import { createHarness, getMessageText, type Harness } from "../harness.ts";

function seedHistory(harness: Harness, content = `old answer ${"history ".repeat(1000)}`): void {
	const timestamp = Date.now() - 1000;
	harness.sessionManager.appendMessage({
		role: "user",
		content: [{ type: "text", text: "old turn" }],
		timestamp,
	});
	harness.sessionManager.appendMessage({
		...fauxAssistantMessage(content),
		timestamp: timestamp + 1,
	});
	harness.session.agent.state.messages = harness.sessionManager.buildSessionContext().messages;
}

function largeResultTool(execute?: () => void): AgentTool {
	return {
		name: "large_result",
		label: "Large result",
		description: "Return a large tool result",
		parameters: Type.Object({}),
		execute: async () => {
			execute?.();
			return {
				content: [{ type: "text", text: `large-result:${"x".repeat(1000)}` }],
				details: {},
			};
		},
	};
}

describe("#6879 mid-turn compaction", () => {
	const harnesses: Harness[] = [];

	afterEach(() => {
		while (harnesses.length > 0) harnesses.pop()?.cleanup();
	});

	it("compacts before the immediate next provider request without duplicating messages", async () => {
		const harness = await createHarness({
			tools: [largeResultTool()],
			models: [{ id: "faux-1", contextWindow: 1000, maxTokens: 100 }],
			settings: { compaction: { enabled: true, keepRecentTokens: 1000, reserveTokens: 500 } },
			extensionFactories: [
				(pi) => {
					pi.on("session_before_compact", (event) => {
						pi.setActiveTools([]);
						return {
							compaction: {
								summary: "compacted tool turn",
								firstKeptEntryId: event.preparation.firstKeptEntryId,
								tokensBefore: event.preparation.tokensBefore,
								details: {},
							},
						};
					});
				},
			],
		});
		harnesses.push(harness);
		seedHistory(harness);

		let compactedBeforeNextRequest = false;
		let refreshedToolsReachedNextRequest = false;
		harness.setResponses([
			fauxAssistantMessage(fauxToolCall("large_result", {}), { stopReason: "toolUse" }),
			(context) => {
				compactedBeforeNextRequest = harness.eventsOfType("compaction_end").length === 1;
				refreshedToolsReachedNextRequest = context.tools?.length === 0;
				return fauxAssistantMessage("done after compaction");
			},
		]);

		await harness.session.prompt("start");

		expect(compactedBeforeNextRequest).toBe(true);
		expect(refreshedToolsReachedNextRequest).toBe(true);
		expect(harness.eventsOfType("compaction_end")).toHaveLength(1);
		expect(harness.session.messages.filter((message) => message.role === "toolResult")).toHaveLength(1);
		expect(
			harness.session.messages.filter((message) => getMessageText(message) === "done after compaction"),
		).toHaveLength(1);
	});

	it("runs existing turn preparation against the compacted context", async () => {
		let preparationCalls = 0;
		let firstPreparationSawCompactedContext = false;
		const preparedMarker = "prepared-after-compaction";
		const harness = await createHarness({
			tools: [largeResultTool()],
			models: [{ id: "faux-1", contextWindow: 1000, maxTokens: 100 }],
			settings: { compaction: { enabled: true, keepRecentTokens: 1000, reserveTokens: 500 } },
			prepareNextTurnWithContext: (turn) => {
				preparationCalls++;
				if (preparationCalls === 1) {
					firstPreparationSawCompactedContext = turn.context.messages.some(
						(message) => message.role === "compactionSummary",
					);
				}
				return {
					context: {
						...turn.context,
						messages: [
							...turn.context.messages,
							{
								role: "user",
								content: [{ type: "text", text: preparedMarker }],
								timestamp: Date.now(),
							},
						],
					},
				};
			},
			extensionFactories: [
				(pi) => {
					pi.on("session_before_compact", (event) => ({
						compaction: {
							summary: "compacted before preparation",
							firstKeptEntryId: event.preparation.firstKeptEntryId,
							tokensBefore: event.preparation.tokensBefore,
							details: {},
						},
					}));
				},
			],
		});
		harnesses.push(harness);
		seedHistory(harness);

		let preparedMessageReachedProvider = false;
		harness.setResponses([
			fauxAssistantMessage(fauxToolCall("large_result", {}), { stopReason: "toolUse" }),
			(context) => {
				preparedMessageReachedProvider = context.messages.some(
					(message) => message.role === "user" && getMessageText(message) === preparedMarker,
				);
				return fauxAssistantMessage("done after preparation");
			},
		]);

		await harness.session.prompt("start");

		expect(firstPreparationSawCompactedContext).toBe(true);
		expect(preparedMessageReachedProvider).toBe(true);
	});

	it("stops before the next provider request when required compaction is cancelled", async () => {
		let harness: Harness;
		harness = await createHarness({
			tools: [
				largeResultTool(() => {
					harness.session.agent.steer({
						role: "user",
						content: [{ type: "text", text: "queued after failed compaction" }],
						timestamp: Date.now(),
					});
				}),
			],
			models: [{ id: "faux-1", contextWindow: 1000, maxTokens: 100 }],
			settings: { compaction: { enabled: true, keepRecentTokens: 1000, reserveTokens: 500 } },
			extensionFactories: [
				(pi) => {
					pi.on("session_before_compact", () => ({ cancel: true }));
				},
			],
		});
		harnesses.push(harness);
		seedHistory(harness);
		harness.setResponses([
			fauxAssistantMessage(fauxToolCall("large_result", {}), { stopReason: "toolUse" }),
			fauxAssistantMessage("must not be requested"),
		]);

		await harness.session.prompt("start");

		expect(harness.getPendingResponseCount()).toBe(1);
		expect(harness.eventsOfType("compaction_end")).toHaveLength(1);
		expect(harness.session.messages.at(-1)).toMatchObject({
			role: "assistant",
			stopReason: "error",
			errorMessage: "Auto-compaction required before the next turn, but compaction did not complete.",
		});
	});

	it("keeps a completed final response when post-run compaction is cancelled", async () => {
		const harness = await createHarness({
			models: [{ id: "faux-1", contextWindow: 1000, maxTokens: 100 }],
			settings: { compaction: { enabled: true, keepRecentTokens: 1000, reserveTokens: 500 } },
			extensionFactories: [
				(pi) => {
					pi.on("session_before_compact", () => ({ cancel: true }));
				},
			],
		});
		harnesses.push(harness);
		seedHistory(harness);
		harness.setResponses([fauxAssistantMessage("completed response")]);

		await harness.session.prompt("start");

		expect(harness.getPendingResponseCount()).toBe(0);
		expect(harness.eventsOfType("compaction_end")).toHaveLength(1);
		expect(harness.session.messages.at(-1)).toMatchObject({ role: "assistant", stopReason: "stop" });
		expect(getMessageText(harness.session.messages.at(-1)!)).toBe("completed response");
	});

	it("propagates active-run cancellation to inline compaction", async () => {
		let compactionStarted: (() => void) | undefined;
		const sawCompaction = new Promise<void>((resolve) => {
			compactionStarted = resolve;
		});
		const harness = await createHarness({
			tools: [largeResultTool()],
			models: [{ id: "faux-1", contextWindow: 1000, maxTokens: 100 }],
			settings: { compaction: { enabled: true, keepRecentTokens: 1000, reserveTokens: 500 } },
			extensionFactories: [
				(pi) => {
					pi.on("session_before_compact", async (event) => {
						compactionStarted?.();
						await new Promise<void>((resolve) => {
							if (event.signal.aborted) {
								resolve();
								return;
							}
							event.signal.addEventListener("abort", () => resolve(), { once: true });
						});
						return { cancel: true };
					});
				},
			],
		});
		harnesses.push(harness);
		seedHistory(harness);
		harness.setResponses([
			fauxAssistantMessage(fauxToolCall("large_result", {}), { stopReason: "toolUse" }),
			fauxAssistantMessage("must not be requested"),
		]);

		const prompt = harness.session.prompt("start");
		await sawCompaction;
		await Promise.all([harness.session.abort(), prompt]);

		expect(harness.getPendingResponseCount()).toBe(1);
		expect(harness.session.messages.at(-1)).toMatchObject({ role: "assistant", stopReason: "aborted" });
	});

	it("includes eligible queued steering in the threshold estimate", async () => {
		let harness: Harness;
		const queuedText = `queued-marker:${"q".repeat(12_000)}`;
		harness = await createHarness({
			tools: [
				largeResultTool(() => {
					harness.session.agent.steer({
						role: "user",
						content: [{ type: "text", text: queuedText }],
						timestamp: Date.now(),
					});
				}),
			],
			models: [{ id: "faux-1", contextWindow: 5000, maxTokens: 100 }],
			settings: { compaction: { enabled: true, keepRecentTokens: 500, reserveTokens: 1000 } },
			extensionFactories: [
				(pi) => {
					pi.on("session_before_compact", (event) => ({
						compaction: {
							summary: "compacted before queued steering",
							firstKeptEntryId: event.preparation.firstKeptEntryId,
							tokensBefore: event.preparation.tokensBefore,
							details: {},
						},
					}));
				},
			],
		});
		harnesses.push(harness);
		seedHistory(harness, `old answer ${"history ".repeat(500)}`);

		let compactedBeforeQueuedRequest = false;
		let queuedMessageReachedProvider = false;
		harness.setResponses([
			fauxAssistantMessage(fauxToolCall("large_result", {}), { stopReason: "toolUse" }),
			(context) => {
				compactedBeforeQueuedRequest = harness.eventsOfType("compaction_end").length > 0;
				queuedMessageReachedProvider = context.messages.some(
					(message) => message.role === "user" && getMessageText(message) === queuedText,
				);
				return fauxAssistantMessage("done after steering");
			},
		]);

		await harness.session.prompt("start");

		expect(compactedBeforeQueuedRequest).toBe(true);
		expect(queuedMessageReachedProvider).toBe(true);
	});
});
