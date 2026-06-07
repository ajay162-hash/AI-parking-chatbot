"use client";

import { motion } from "framer-motion";

export function TypingIndicator() {
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: 8 }}
      transition={{ duration: 0.2 }}
      className="flex items-end gap-3 px-4 py-2"
    >
      {/* Bot avatar */}
      <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-amber-500/15 border border-amber-500/20 text-sm">
        🅿️
      </div>

      {/* Bubble */}
      <div className="flex items-center gap-2 rounded-2xl rounded-bl-sm bg-card border border-border px-4 py-3 shadow-sm">
        <div className="flex items-center gap-1.5">
          {[0, 0.16, 0.32].map((delay, i) => (
            <span
              key={i}
              className="inline-block h-1.5 w-1.5 rounded-full bg-muted-foreground animate-bounce"
              style={{ animationDelay: `${delay}s`, animationDuration: "0.9s" }}
            />
          ))}
        </div>
        <span className="text-xs text-muted-foreground select-none">
          ParkBot is thinking…
        </span>
      </div>
    </motion.div>
  );
}
