"use client";

import { useEffect, useRef } from "react";
import { AnimatePresence } from "framer-motion";
import { Database, GitBranch, MessageSquare, Zap } from "lucide-react";
import { MessageBubble } from "@/components/chat/MessageBubble";
import { TypingIndicator } from "@/components/chat/TypingIndicator";
import type { Message } from "@/lib/types";

// ── Empty / welcome state ───────────────────────────────────────────────────

const SUGGESTED = [
  { icon: <MessageSquare className="h-4 w-4" />, text: "What are the parking hours?" },
  { icon: <Database className="h-4 w-4" />, text: "List all available parking spaces" },
  { icon: <GitBranch className="h-4 w-4" />, text: "I'd like to book a parking space" },
  { icon: <Zap className="h-4 w-4" />, text: "How much does parking cost?" },
];

interface EmptyStateProps {
  onSuggestion: (text: string) => void;
}

function EmptyState({ onSuggestion }: EmptyStateProps) {
  return (
    <div className="flex flex-1 flex-col items-center justify-center px-6 py-12 text-center">
      <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-amber-500/15 border border-amber-500/20 text-2xl select-none shadow-lg shadow-amber-500/10">
        🅿️
      </div>
      <h2 className="mb-1.5 text-xl font-semibold tracking-tight text-foreground">
        How can I help?
      </h2>
      <p className="mb-8 max-w-xs text-sm text-muted-foreground leading-relaxed">
        Ask about parking availability, hours, pricing — or book a space.
      </p>

      <div className="grid w-full max-w-md grid-cols-2 gap-2">
        {SUGGESTED.map((s) => (
          <button
            key={s.text}
            onClick={() => onSuggestion(s.text)}
            className="
              flex items-center gap-2.5 rounded-xl border border-border/60 bg-card
              px-3.5 py-3 text-left text-xs text-muted-foreground
              transition-all duration-150
              hover:border-amber-500/40 hover:bg-amber-500/5 hover:text-foreground
              active:scale-[0.98]
            "
          >
            <span className="shrink-0 text-amber-500/70">{s.icon}</span>
            {s.text}
          </button>
        ))}
      </div>
    </div>
  );
}

// ── ChatWindow ───────────────────────────────────────────────────────────────

interface ChatWindowProps {
  messages: Message[];
  isLoading: boolean;
  onApproval: (decision: "approve" | "refuse", reason?: string) => void;
  onSuggestion: (text: string) => void;
}

export function ChatWindow({
  messages,
  isLoading,
  onApproval,
  onSuggestion,
}: ChatWindowProps) {
  const bottomRef = useRef<HTMLDivElement>(null);

  // Auto-scroll whenever messages change or loading indicator appears
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isLoading]);

  return (
    <div className="flex flex-1 flex-col overflow-hidden">
      <div className="flex-1 overflow-y-auto scroll-smooth">
        {messages.length === 0 && !isLoading ? (
          <EmptyState onSuggestion={onSuggestion} />
        ) : (
          <div className="mx-auto max-w-3xl space-y-1 py-4">
            <AnimatePresence initial={false}>
              {messages.map((msg) => (
                <MessageBubble
                  key={msg.id}
                  message={msg}
                  onApproval={onApproval}
                />
              ))}
              {/* Show typing indicator only when loading AND no streaming bubble exists yet */}
              {isLoading && !messages.some((m) => m.isStreaming) && (
                <TypingIndicator />
              )}
            </AnimatePresence>
            <div ref={bottomRef} className="h-4" />
          </div>
        )}
      </div>
    </div>
  );
}
