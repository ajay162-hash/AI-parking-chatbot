"use client";

import Link from "next/link";
import { AnimatePresence } from "framer-motion";
import { Bot, Plus } from "lucide-react";
import { ChatWindow } from "@/components/chat/ChatWindow";
import { InputBar } from "@/components/chat/InputBar";
import { AgentFlow } from "@/components/agents/AgentFlow";
import { useChat } from "@/hooks/useChat";

export default function ChatPage() {
  const { messages, isLoading, sendMessage, submitApproval, clearMessages, agentPhase, activeAgent } =
    useChat();

  return (
    <div className="flex h-screen flex-col bg-background">
      {/* ── Top nav ───────────────────────────────────────────────────── */}
      <header className="flex h-13 shrink-0 items-center justify-between border-b border-border/40 bg-background/95 px-4 backdrop-blur-sm">
        <Link
          href="/"
          className="flex items-center gap-2.5 transition-opacity hover:opacity-80"
        >
          <div className="flex h-7 w-7 items-center justify-center rounded-md bg-amber-500 shadow-md shadow-amber-500/30">
            <Bot className="h-4 w-4 text-black" />
          </div>
          <span className="font-semibold tracking-tight text-foreground">ParkBot</span>
        </Link>

        <button
          onClick={clearMessages}
          className="
            flex items-center gap-1.5 rounded-lg border border-border/60
            bg-card px-3 py-1.5 text-xs font-medium text-muted-foreground
            transition-all duration-150
            hover:border-amber-500/40 hover:text-foreground
            active:scale-95
          "
        >
          <Plus className="h-3.5 w-3.5" />
          New Chat
        </button>
      </header>

      {/* ── Chat area ─────────────────────────────────────────────────── */}
      <ChatWindow
        messages={messages}
        isLoading={isLoading}
        onApproval={submitApproval}
        onSuggestion={sendMessage}
      />

      {/* ── Agent routing visualization ─────────────────────────────── */}
      <AnimatePresence>
        {agentPhase !== "idle" && (
          <AgentFlow phase={agentPhase} activeAgent={activeAgent} />
        )}
      </AnimatePresence>

      {/* ── Input ─────────────────────────────────────────────────────── */}
      <InputBar onSend={sendMessage} disabled={isLoading} />
    </div>
  );
}
