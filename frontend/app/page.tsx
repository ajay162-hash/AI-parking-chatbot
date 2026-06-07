"use client";

import { useEffect, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Bot, Cpu, Database, GitBranch, MessageSquare, Zap } from "lucide-react";

type HealthStatus = "checking" | "ok" | "error";

interface AgentNode {
  id: string;
  label: string;
  icon: React.ReactNode;
  color: string;
  glow: string;
}

const agents: AgentNode[] = [
  {
    id: "supervisor",
    label: "Supervisor",
    icon: <GitBranch className="w-4 h-4" />,
    color: "text-amber-400 border-amber-500/50 bg-amber-500/10",
    glow: "shadow-amber-500/20",
  },
  {
    id: "rag",
    label: "RAG Agent",
    icon: <Database className="w-4 h-4" />,
    color: "text-orange-400 border-orange-500/50 bg-orange-500/10",
    glow: "shadow-orange-500/20",
  },
  {
    id: "hitl",
    label: "HITL Agent",
    icon: <Cpu className="w-4 h-4" />,
    color: "text-rose-400 border-rose-500/50 bg-rose-500/10",
    glow: "shadow-rose-500/20",
  },
  {
    id: "mcp",
    label: "MCP Tools",
    icon: <Zap className="w-4 h-4" />,
    color: "text-emerald-400 border-emerald-500/50 bg-emerald-500/10",
    glow: "shadow-emerald-500/20",
  },
];

function StatusBadge({ status }: { status: HealthStatus }) {
  const config = {
    checking: { dot: "bg-amber-400 animate-pulse", text: "Connecting…", cls: "text-amber-400" },
    ok: { dot: "bg-emerald-400", text: "API online", cls: "text-emerald-400" },
    error: { dot: "bg-rose-400", text: "API offline", cls: "text-rose-400" },
  }[status];

  return (
    <span className={`inline-flex items-center gap-2 text-sm font-medium ${config.cls}`}>
      <span className={`inline-block w-2 h-2 rounded-full ${config.dot}`} />
      {config.text}
    </span>
  );
}

export default function Home() {
  const [health, setHealth] = useState<HealthStatus>("checking");

  useEffect(() => {
    const check = async () => {
      try {
        const res = await fetch("/api/health", { cache: "no-store" });
        setHealth(res.ok ? "ok" : "error");
      } catch {
        setHealth("error");
      }
    };
    check();
    const interval = setInterval(check, 15_000);
    return () => clearInterval(interval);
  }, []);

  return (
    <div className="flex min-h-screen flex-col bg-background">
      {/* Nav */}
      <header className="sticky top-0 z-50 w-full border-b border-border/40 bg-background/90 backdrop-blur-sm">
        <div className="mx-auto flex h-14 max-w-6xl items-center justify-between px-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-7 w-7 items-center justify-center rounded-md bg-amber-500 shadow-lg shadow-amber-500/30">
              <Bot className="h-4 w-4 text-black" />
            </div>
            <span className="font-semibold tracking-tight text-foreground">ParkBot</span>
          </div>
          <StatusBadge status={health} />
        </div>
      </header>

      {/* Hero */}
      <main className="flex flex-1 flex-col items-center justify-center px-6 py-24">
        <motion.div
          initial={{ opacity: 0, y: 24 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5, ease: "easeOut" }}
          className="flex flex-col items-center text-center max-w-2xl gap-6"
        >
          <div className="inline-flex items-center gap-2 rounded-full border border-amber-500/30 bg-amber-500/10 px-3 py-1 text-xs font-medium text-amber-400">
            <Zap className="h-3 w-3" />
            Powered by LangGraph multi-agent supervisor
          </div>

          <h1 className="text-5xl font-bold tracking-tight text-foreground">
            AI Parking{" "}
            <span className="bg-gradient-to-r from-amber-400 to-orange-500 bg-clip-text text-transparent">
              Assistant
            </span>
          </h1>

          <p className="text-lg text-muted-foreground leading-relaxed">
            Intelligent parking reservations with real-time availability,
            human-in-the-loop approvals, and RAG-powered Q&A — all in one
            conversational interface.
          </p>

          <motion.a
            href="/chat"
            whileHover={{ scale: 1.03 }}
            whileTap={{ scale: 0.97 }}
            className="mt-2 inline-flex items-center gap-2.5 rounded-lg bg-amber-500 px-6 py-3 text-sm font-semibold text-black shadow-lg shadow-amber-500/25 transition-all hover:bg-amber-400 hover:shadow-amber-500/40"
          >
            <MessageSquare className="h-4 w-4" />
            Launch Chat
          </motion.a>
        </motion.div>

        {/* Agent graph visualization */}
        <motion.div
          initial={{ opacity: 0, y: 32 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.2, ease: "easeOut" }}
          className="mt-20 w-full max-w-3xl"
        >
          <p className="mb-6 text-center text-xs font-medium uppercase tracking-widest text-muted-foreground">
            Multi-Agent Architecture
          </p>

          {/* Supervisor node */}
          <div className="flex justify-center mb-4">
            <motion.div
              initial={{ opacity: 0, scale: 0.9 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ delay: 0.3 }}
              className={`flex items-center gap-2 rounded-lg border px-4 py-2.5 text-sm font-semibold shadow-lg ${agents[0].color} ${agents[0].glow}`}
            >
              {agents[0].icon}
              {agents[0].label}
            </motion.div>
          </div>

          {/* Connector line */}
          <div className="flex justify-center mb-4">
            <div className="h-6 w-px bg-border" />
          </div>

          {/* Sub-agent row */}
          <div className="grid grid-cols-3 gap-4">
            <AnimatePresence>
              {agents.slice(1).map((agent, i) => (
                <motion.div
                  key={agent.id}
                  initial={{ opacity: 0, y: 16 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: 0.4 + i * 0.1 }}
                  className={`flex flex-col items-center gap-2.5 rounded-xl border p-4 text-sm font-medium shadow-lg ${agent.color} ${agent.glow}`}
                >
                  <span className="rounded-md border border-current/30 p-1.5">
                    {agent.icon}
                  </span>
                  {agent.label}
                </motion.div>
              ))}
            </AnimatePresence>
          </div>
        </motion.div>
      </main>

      {/* Footer */}
      <footer className="border-t border-border/40 py-6 text-center text-xs text-muted-foreground">
        ParkBot scaffold — FastAPI{" "}
        <span className="text-amber-500/70">:8000</span>
        {" "}·{" "}Next.js{" "}
        <span className="text-amber-500/70">:3000</span>
      </footer>
    </div>
  );
}

