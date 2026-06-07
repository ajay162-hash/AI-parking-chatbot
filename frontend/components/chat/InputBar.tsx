"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Send } from "lucide-react";
import { motion } from "framer-motion";

interface InputBarProps {
  onSend: (message: string) => void;
  disabled?: boolean;
}

export function InputBar({ onSend, disabled = false }: InputBarProps) {
  const [value, setValue] = useState("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Auto-resize textarea up to 200 px
  const resize = useCallback(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, []);

  useEffect(() => {
    resize();
  }, [value, resize]);

  const handleSubmit = useCallback(() => {
    const trimmed = value.trim();
    if (!trimmed || disabled) return;
    onSend(trimmed);
    setValue("");
    // Reset height after clearing
    setTimeout(() => {
      if (textareaRef.current) textareaRef.current.style.height = "auto";
    }, 0);
  }, [value, disabled, onSend]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  const canSend = value.trim().length > 0 && !disabled;

  return (
    <div className="border-t border-border/50 bg-background/95 backdrop-blur-sm px-4 py-3">
      <div className="mx-auto max-w-3xl">
        <div
          className={`
            flex items-end gap-3 rounded-xl border bg-card px-4 py-2.5
            transition-all duration-200
            ${disabled ? "border-border/40 opacity-70" : "border-border/70 focus-within:border-amber-500/60 focus-within:shadow-[0_0_0_3px_rgba(245,158,11,0.12)]"}
          `}
        >
          <textarea
            ref={textareaRef}
            rows={1}
            value={value}
            onChange={(e) => setValue(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={disabled}
            placeholder="Ask about parking or book a space…"
            className="
              flex-1 resize-none bg-transparent text-sm text-foreground
              placeholder:text-muted-foreground/60
              focus:outline-none
              min-h-[24px] max-h-[200px] leading-6
              disabled:cursor-not-allowed
            "
          />

          <motion.button
            onClick={handleSubmit}
            disabled={!canSend}
            whileHover={canSend ? { scale: 1.05 } : {}}
            whileTap={canSend ? { scale: 0.95 } : {}}
            className={`
              flex h-8 w-8 shrink-0 items-center justify-center rounded-lg
              transition-all duration-200 focus:outline-none
              ${
                canSend
                  ? "bg-amber-500 text-black shadow-md shadow-amber-500/30 hover:bg-amber-400 hover:shadow-amber-500/50"
                  : "bg-muted text-muted-foreground cursor-not-allowed"
              }
            `}
            aria-label="Send message"
          >
            <Send className="h-3.5 w-3.5" strokeWidth={2.5} />
          </motion.button>
        </div>

        <p className="mt-1.5 text-center text-[11px] text-muted-foreground/50">
          Enter to send · Shift+Enter for newline
        </p>
      </div>
    </div>
  );
}
