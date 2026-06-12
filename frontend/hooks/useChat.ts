"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import * as api from "@/lib/api";
import type { Message } from "@/lib/types";
import { simulateTypewriter } from "@/lib/typewriter";
import type { AgentPhase } from "@/components/agents/AgentFlow";

function newId(): string {
  return typeof crypto !== "undefined"
    ? crypto.randomUUID()
    : Math.random().toString(36).slice(2);
}

export interface UseChatReturn {
  messages: Message[];
  isLoading: boolean;
  sessionId: string | null;
  agentPhase: AgentPhase;
  activeAgent: string | null;
  sendMessage: (content: string) => Promise<void>;
  submitApproval: (
    decision: "approve" | "refuse",
    reason?: string,
  ) => Promise<void>;
  clearMessages: () => void;
}

export function useChat(): UseChatReturn {
  const [messages, setMessages] = useState<Message[]>([]);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [agentPhase, setAgentPhase] = useState<AgentPhase>("idle");
  const [activeAgent, setActiveAgent] = useState<string | null>(null);
  const completeTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  // Synchronous in-flight guard — prevents double-submit regardless of stale closures.
  const isSendingRef = useRef(false);
  // Ref mirror of sessionId so sendMessage can read the latest value without
  // being in its dependency array (which would recreate it on every API round-trip).
  const sessionIdRef = useRef<string | null>(null);

  // Clear the auto-hide timer on unmount.
  useEffect(() => {
    return () => {
      if (completeTimerRef.current) clearTimeout(completeTimerRef.current);
    };
  }, []);

  const append = useCallback((msg: Message) => {
    setMessages((prev) => [...prev, msg]);
  }, []);

  const updateById = useCallback((id: string, updater: (m: Message) => Message) => {
    setMessages((prev) => prev.map((m) => (m.id === id ? updater(m) : m)));
  }, []);

  const sendMessage = useCallback(
    async (content: string) => {
      // isSendingRef is synchronous — no stale-closure risk unlike isLoading state.
      if (!content.trim() || isSendingRef.current) return;
      isSendingRef.current = true;

      const trimmed = content.trim();
      const pendingId = newId();

      append({
        id: newId(),
        role: "user",
        content: trimmed,
        timestamp: new Date(),
      });

      append({
        id: pendingId,
        role: "assistant",
        content: "",
        timestamp: new Date(),
        isStreaming: true,
      });

      setIsLoading(true);
      setAgentPhase("active");
      setActiveAgent(null);
      if (completeTimerRef.current) clearTimeout(completeTimerRef.current);

      console.log("[sendMessage] POST  msg=%o  sessionId=%o",
        trimmed.slice(0, 40), sessionIdRef.current);

      try {
        const response = await api.sendMessage(trimmed, sessionIdRef.current ?? undefined);
        console.log("[sendMessage] response  type=%o  route=%o  session=%o",
          response.type, response.route, response.session_id);
        // Keep both the ref and state in sync.
        sessionIdRef.current = response.session_id;
        setSessionId(response.session_id);

        if (response.type === "approval_required") {
          updateById(pendingId, (m) => ({
            ...m,
            content:
              "I've gathered all the details for your reservation. Please review and confirm:",
            isStreaming: false,
            isApproval: true,
            approvalPayload: response.approval_payload ?? undefined,
          }));
          // HITL always handles bookings.
          setActiveAgent("hitl");
        } else {
          const full = response.content ?? "(no response)";
          // Reveal the response word-by-word for a live streaming feel.
          await simulateTypewriter(full, (acc) => {
            updateById(pendingId, (m) => ({
              ...m,
              content: acc,
              isStreaming: true,
            }));
          });
          // Finalize: mark complete and attach route badge.
          updateById(pendingId, (m) => ({
            ...m,
            content: full,
            route: response.route ?? undefined,
            isStreaming: false,
          }));
          // Derive agent from the route tag the backend now returns:
          //   "rag_agent"  → RAG information agent  (📚)
          //   "hitl_agent" → HITL booking agent      (🎫)
          //   "mcp_agent"  → MCP direct tool call    (⚡)
          //   undefined    → fallback to RAG (direct supervisor answer)
          const ROUTE_MAP: Record<string, string> = {
            rag_agent: "rag",
            hitl_agent: "hitl",
            mcp_agent: "mcp",
          };
          const agent =
            (response.route ? ROUTE_MAP[response.route] : undefined) ?? "rag";
          console.log("[AgentFlow] route=", response.route, "→ agent=", agent);
          setActiveAgent(agent);
        }

        // Show "complete" ring, then auto-hide after 2.5 s.
        setAgentPhase("complete");
        completeTimerRef.current = setTimeout(() => {
          setAgentPhase("idle");
        }, 2500);
      } catch {
        updateById(pendingId, (m) => ({
          ...m,
          content:
            "Sorry, something went wrong connecting to the server. Please try again.",
          isStreaming: false,
        }));
        setAgentPhase("idle");
      } finally {
        isSendingRef.current = false;
        setIsLoading(false);
      }
    },
    // append and updateById are stable (useCallback with []). sessionId and
    // isLoading are intentionally excluded — they are read via refs or the
    // isSendingRef guard, preventing sendMessage from being recreated on every
    // API round-trip (which caused InputBar's handleSubmit to re-fire with a
    // stale non-empty value after the typewriter finished).
    [append, updateById],
  );

  const submitApproval = useCallback(
    async (decision: "approve" | "refuse", reason?: string) => {
      if (!sessionId || isLoading) return;

      setIsLoading(true);
      try {
        const response = await api.approveBooking(sessionId, decision, reason);
        append({
          id: newId(),
          role: "assistant",
          content: response.content,
          timestamp: new Date(),
        });
      } catch {
        append({
          id: newId(),
          role: "assistant",
          content: "Error processing your decision. Please try again.",
          timestamp: new Date(),
        });
      } finally {
        setIsLoading(false);
      }
    },
    [sessionId, isLoading, append],
  );

  const clearMessages = useCallback(() => {
    setMessages([]);
    sessionIdRef.current = null;   // reset ref so next message starts a fresh session
    setSessionId(null);
    setAgentPhase("idle");
    setActiveAgent(null);
  }, []);

  return { messages, isLoading, sessionId, agentPhase, activeAgent, sendMessage, submitApproval, clearMessages };
}
