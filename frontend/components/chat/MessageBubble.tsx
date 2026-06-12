"use client";

import { useState } from "react";
import { motion } from "framer-motion";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { CheckCircle, XCircle } from "lucide-react";
import type { ApprovalPayload, Message } from "@/lib/types";

// ── Helpers ─────────────────────────────────────────────────────────────────

function formatTs(iso: string): string {
  try {
    return new Intl.DateTimeFormat("en-IN", {
      timeZone: "Asia/Kolkata",
      month: "short",
      day: "numeric",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    }).format(new Date(iso));
  } catch {
    return iso;
  }
}

function formatTime(d: Date): string {
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

// ── Route badge ──────────────────────────────────────────────────────────────

const ROUTE_META: Record<string, { label: string; dot: string }> = {
  rag_agent: { label: "via RAG Agent", dot: "bg-orange-400" },
  hitl_agent: { label: "via Booking Agent", dot: "bg-rose-400" },
  mcp: { label: "via MCP Tools", dot: "bg-emerald-400" },
};

function RouteBadge({ route }: { route: string }) {
  const key = Object.keys(ROUTE_META).find((k) => route.toLowerCase().includes(k));
  const meta = key ? ROUTE_META[key] : null;
  if (!meta) return null;

  return (
    <span className="inline-flex items-center gap-1.5 mt-1.5 text-[11px] text-muted-foreground">
      <span className={`inline-block h-1.5 w-1.5 rounded-full ${meta.dot}`} />
      {meta.label}
    </span>
  );
}

// ── Markdown renderer ────────────────────────────────────────────────────────

function MarkdownContent({ content }: { content: string }) {
  return (
    <ReactMarkdown
      remarkPlugins={[remarkGfm]}
      components={{
        p: ({ children }) => (
          <p className="mb-2 last:mb-0 leading-relaxed">{children}</p>
        ),
        ul: ({ children }) => (
          <ul className="mb-2 list-disc space-y-0.5 pl-4">{children}</ul>
        ),
        ol: ({ children }) => (
          <ol className="mb-2 list-decimal space-y-0.5 pl-4">{children}</ol>
        ),
        li: ({ children }) => <li className="leading-relaxed">{children}</li>,
        strong: ({ children }) => (
          <strong className="font-semibold text-foreground">{children}</strong>
        ),
        em: ({ children }) => <em className="italic">{children}</em>,
        code: ({ children }) => (
          <code className="rounded bg-muted px-1 py-0.5 font-mono text-xs">
            {children}
          </code>
        ),
        pre: ({ children }) => (
          <pre className="mb-2 overflow-x-auto rounded-lg bg-muted p-3 font-mono text-xs">
            {children}
          </pre>
        ),
        h1: ({ children }) => (
          <h1 className="mb-2 text-base font-bold">{children}</h1>
        ),
        h2: ({ children }) => (
          <h2 className="mb-1.5 text-sm font-semibold">{children}</h2>
        ),
        h3: ({ children }) => (
          <h3 className="mb-1 text-sm font-semibold text-muted-foreground">
            {children}
          </h3>
        ),
        a: ({ href, children }) => (
          <a
            href={href}
            className="text-amber-400 underline underline-offset-2 hover:text-amber-300"
            target="_blank"
            rel="noopener noreferrer"
          >
            {children}
          </a>
        ),
        blockquote: ({ children }) => (
          <blockquote className="mb-2 border-l-2 border-amber-500/40 pl-3 text-muted-foreground italic">
            {children}
          </blockquote>
        ),
      }}
    >
      {content}
    </ReactMarkdown>
  );
}

function StreamingCursor() {
  return (
    <span
      className="ml-1 inline-block align-baseline text-amber-400 animate-pulse"
      aria-hidden="true"
    >
      ▌
    </span>
  );
}

// ── Approval card ────────────────────────────────────────────────────────────

interface ApprovalCardProps {
  payload: ApprovalPayload;
  onApproval: (decision: "approve" | "refuse", reason?: string) => void;
}

function ApprovalCard({ payload, onApproval }: ApprovalCardProps) {
  const [step, setStep] = useState<"review" | "refusing">("review");
  const [reason, setReason] = useState("");
  const [decided, setDecided] = useState(false);

  const handleApprove = () => {
    setDecided(true);
    onApproval("approve");
  };

  const handleRefuseConfirm = () => {
    setDecided(true);
    onApproval("refuse", reason.trim() || undefined);
  };

  const rows: [string, string][] = [
    ["Reservation ID", payload.reservation_id ?? "—"],
    ["Guest", `${payload.name} ${payload.surname}`],
    ["Plate", payload.car_number],
    ["Space", payload.space_id],
    ["From", formatTs(payload.start_time)],
    ["To", formatTs(payload.end_time)],
  ];

  return (
    <div className="mt-2 w-full max-w-sm rounded-xl border border-amber-500/25 bg-amber-500/5 overflow-hidden">
      {/* Header */}
      <div className="flex items-center gap-2 border-b border-amber-500/20 bg-amber-500/10 px-4 py-2.5">
        <span className="text-base">🅿️</span>
        <span className="text-xs font-semibold uppercase tracking-wider text-amber-400">
          Reservation Approval
        </span>
      </div>

      {/* Detail rows */}
      <div className="divide-y divide-border/50 px-4">
        {rows.map(([label, value]) => (
          <div key={label} className="flex items-center justify-between gap-4 py-2">
            <span className="text-xs text-muted-foreground w-28 shrink-0">{label}</span>
            <span className="text-xs font-medium text-foreground text-right truncate">
              {value}
            </span>
          </div>
        ))}
      </div>

      {/* Actions */}
      {!decided && (
        <div className="px-4 py-3 space-y-2">
          {step === "review" ? (
            <div className="flex gap-2">
              <button
                onClick={handleApprove}
                className="flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-amber-500 px-3 py-2 text-xs font-semibold text-black shadow-md shadow-amber-500/20 transition-all hover:bg-amber-400 hover:shadow-amber-500/40 active:scale-95"
              >
                <CheckCircle className="h-3.5 w-3.5" />
                Approve
              </button>
              <button
                onClick={() => setStep("refusing")}
                className="flex flex-1 items-center justify-center gap-1.5 rounded-lg border border-border bg-card px-3 py-2 text-xs font-semibold text-muted-foreground transition-all hover:border-rose-500/40 hover:text-rose-400 active:scale-95"
              >
                <XCircle className="h-3.5 w-3.5" />
                Refuse
              </button>
            </div>
          ) : (
            <div className="space-y-2">
              <textarea
                value={reason}
                onChange={(e) => setReason(e.target.value)}
                placeholder="Reason for refusal (optional)…"
                rows={2}
                className="w-full resize-none rounded-lg border border-border/70 bg-background px-3 py-2 text-xs text-foreground placeholder:text-muted-foreground/50 focus:border-rose-500/50 focus:outline-none focus:ring-1 focus:ring-rose-500/20"
              />
              <div className="flex gap-2">
                <button
                  onClick={handleRefuseConfirm}
                  className="flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-rose-500/80 px-3 py-2 text-xs font-semibold text-white transition-all hover:bg-rose-500 active:scale-95"
                >
                  <XCircle className="h-3.5 w-3.5" />
                  Confirm Refusal
                </button>
                <button
                  onClick={() => setStep("review")}
                  className="rounded-lg border border-border px-3 py-2 text-xs text-muted-foreground transition-colors hover:text-foreground"
                >
                  Back
                </button>
              </div>
            </div>
          )}
        </div>
      )}

      {decided && (
        <div className="px-4 py-3 text-center text-xs text-muted-foreground">
          Decision submitted ✓
        </div>
      )}
    </div>
  );
}

// ── MessageBubble ────────────────────────────────────────────────────────────

interface MessageBubbleProps {
  message: Message;
  onApproval: (decision: "approve" | "refuse", reason?: string) => void;
}

export function MessageBubble({ message, onApproval }: MessageBubbleProps) {
  const isUser = message.role === "user";

  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.2, ease: "easeOut" }}
      className={`flex items-end gap-3 px-4 py-1.5 ${isUser ? "flex-row-reverse" : "flex-row"}`}
    >
      {/* Avatar */}
      <div
        className={`
          flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-sm select-none
          ${
            isUser
              ? "bg-amber-500/20 border border-amber-500/30"
              : "bg-amber-500/15 border border-amber-500/20"
          }
        `}
      >
        {isUser ? "👤" : "🅿️"}
      </div>

      {/* Bubble + extras */}
      <div
        className={`flex flex-col ${isUser ? "items-end" : "items-start"} max-w-[75%]`}
      >
        <div
          className={`
            rounded-2xl px-4 py-2.5 text-sm leading-relaxed shadow-sm
            ${
              isUser
                ? "rounded-br-sm bg-amber-500 text-black"
                : "rounded-bl-sm bg-card border border-border text-foreground"
            }
          `}
        >
          {isUser ? (
            <span className="whitespace-pre-wrap break-words">{message.content}</span>
          ) : (
            <div className="whitespace-pre-wrap break-words">
              <MarkdownContent content={message.content} />
              {message.isStreaming && message.content ? <StreamingCursor /> : null}
            </div>
          )}
        </div>

        {/* Approval card */}
        {message.isApproval && message.approvalPayload && (
          <ApprovalCard payload={message.approvalPayload} onApproval={onApproval} />
        )}

        {/* Route badge */}
        {!isUser && message.route && <RouteBadge route={message.route} />}

        {/* Timestamp */}
        <span className="mt-1 px-0.5 text-[10px] text-muted-foreground/50">
          {formatTime(message.timestamp)}
        </span>
      </div>
    </motion.div>
  );
}
