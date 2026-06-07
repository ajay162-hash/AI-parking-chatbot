"use client";

import { useEffect, useRef } from "react";
import { motion, AnimatePresence } from "framer-motion";

// ── Types ────────────────────────────────────────────────────────────────────

export type AgentPhase = "idle" | "active" | "complete";

interface AgentFlowProps {
  phase: AgentPhase;
  activeAgent: string | null;
}

// ── Agent metadata ───────────────────────────────────────────────────────────

interface AgentMeta {
  icon: string;
  label: string;
  glow: string;
  ring: string;
}

const AGENT_META: Record<string, AgentMeta> = {
  rag: {
    icon: "📚",
    label: "RAG",
    glow: "shadow-orange-500/40",
    ring: "border-orange-500/60 bg-orange-500/10",
  },
  hitl: {
    icon: "🎫",
    label: "HITL",
    glow: "shadow-rose-500/40",
    ring: "border-rose-500/60 bg-rose-500/10",
  },
  mcp: {
    icon: "⚡",
    label: "MCP",
    glow: "shadow-emerald-500/40",
    ring: "border-emerald-500/60 bg-emerald-500/10",
  },
};

const DEFAULT_AGENT: AgentMeta = {
  icon: "⚡",
  label: "MCP",
  glow: "shadow-emerald-500/40",
  ring: "border-emerald-500/60 bg-emerald-500/10",
};

function getAgentMeta(activeAgent: string | null): AgentMeta {
  if (!activeAgent) return DEFAULT_AGENT;
  const key = Object.keys(AGENT_META).find((k) =>
    activeAgent.toLowerCase().includes(k),
  );
  return key ? AGENT_META[key] : DEFAULT_AGENT;
}

// ── Connector line ───────────────────────────────────────────────────────────

function Connector({ active }: { active: boolean }) {
  return (
    <div className="relative flex w-8 shrink-0 items-center">
      <div className="h-px w-full bg-border/60" />
      {active && (
        <motion.div
          className="absolute left-0 h-px bg-amber-400/70"
          initial={{ width: "0%" }}
          animate={{ width: "100%" }}
          transition={{ duration: 0.4, ease: "easeOut" }}
        />
      )}
    </div>
  );
}

// ── Single node ──────────────────────────────────────────────────────────────

interface NodeProps {
  icon: string;
  label: string;
  active?: boolean;
  done?: boolean;
  pulse?: boolean;
  ringClass?: string;
  glowClass?: string;
  delay?: number;
}

function Node({
  icon,
  label,
  active = false,
  done = false,
  pulse = false,
  ringClass = "border-border bg-card",
  glowClass = "",
  delay = 0,
}: NodeProps) {
  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.75 }}
      animate={{ opacity: 1, scale: 1 }}
      transition={{ duration: 0.25, delay, ease: "easeOut" }}
      className="flex flex-col items-center gap-1"
    >
      <motion.div
        animate={
          pulse
            ? { scale: [1, 1.12, 1], opacity: [0.8, 1, 0.8] }
            : { scale: 1, opacity: 1 }
        }
        transition={
          pulse
            ? { duration: 1, repeat: Infinity, ease: "easeInOut" }
            : { duration: 0.2 }
        }
        className={`
          relative flex h-8 w-8 items-center justify-center rounded-full
          border text-sm shadow-sm transition-all duration-300
          ${active || done ? ringClass : "border-border/50 bg-card/60"}
          ${active || done ? `shadow-md ${glowClass}` : ""}
        `}
      >
        {done ? (
          <span className="text-xs text-emerald-400">✓</span>
        ) : (
          <span className="leading-none">{icon}</span>
        )}
      </motion.div>
      <span className="text-[9px] font-medium text-muted-foreground/70 uppercase tracking-wider select-none">
        {done ? "Done" : label}
      </span>
    </motion.div>
  );
}

// ── AgentFlow ────────────────────────────────────────────────────────────────

export function AgentFlow({ phase, activeAgent }: AgentFlowProps) {
  if (phase === "idle") return null;

  const agentMeta = getAgentMeta(activeAgent);
  const isComplete = phase === "complete";
  const isActive = phase === "active";

  return (
    <motion.div
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: 4 }}
      transition={{ duration: 0.22, ease: "easeOut" }}
      className="
        mx-auto mb-1 flex w-full max-w-3xl items-center justify-center
        gap-0 px-4
      "
    >
      <div
        className="
          flex items-center gap-0 rounded-xl border border-border/40
          bg-card/50 px-4 py-2 backdrop-blur-sm shadow-sm
        "
      >
        {/* User */}
        <Node
          icon="👤"
          label="User"
          delay={0}
        />

        {/* User → Supervisor connector */}
        <Connector active={isActive || isComplete} />

        {/* Supervisor */}
        <Node
          icon="🧠"
          label="Supervisor"
          active={isActive}
          pulse={isActive}
          ringClass="border-amber-500/60 bg-amber-500/10"
          glowClass="shadow-amber-500/30"
          delay={0.06}
        />

        {/* Supervisor → Agent connector */}
        <Connector active={isActive || isComplete} />

        {/* Active agent */}
        <Node
          icon={agentMeta.icon}
          label={agentMeta.label}
          active={isActive || isComplete}
          pulse={isActive}
          ringClass={agentMeta.ring}
          glowClass={agentMeta.glow}
          delay={0.12}
        />

        {/* Agent → Done connector */}
        <Connector active={isComplete} />

        {/* Done */}
        <Node
          icon="✓"
          label="Done"
          done={isComplete}
          active={isComplete}
          ringClass="border-emerald-500/60 bg-emerald-500/10"
          glowClass="shadow-emerald-500/30"
          delay={0.18}
        />
      </div>
    </motion.div>
  );
}
