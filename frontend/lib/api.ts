import type {
  ApprovalPayload,
  ApprovalResponse,
  ChatResponse,
} from "@/lib/types";

export async function sendMessage(
  message: string,
  sessionId?: string,
): Promise<ChatResponse> {
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      message,
      session_id: sessionId ?? null,
    }),
  });

  if (!res.ok) {
    const text = await res.text().catch(() => res.statusText);
    throw new Error(`Chat API ${res.status}: ${text}`);
  }

  return res.json() as Promise<ChatResponse>;
}

export async function approveBooking(
  sessionId: string,
  decision: "approve" | "refuse",
  reason?: string,
): Promise<ApprovalResponse> {
  const res = await fetch("/api/chat/approve", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      session_id: sessionId,
      decision,
      reason: reason ?? null,
    }),
  });

  if (!res.ok) {
    const text = await res.text().catch(() => res.statusText);
    throw new Error(`Approval API ${res.status}: ${text}`);
  }

  return res.json() as Promise<ApprovalResponse>;
}

interface StreamCallbacks {
  onSession: (sessionId: string) => void;
  onToken: (token: string) => void;
  onDone: (response: { content: string; route: string }) => void;
  onApproval: (payload: ApprovalPayload) => void;
  onError: (error: string) => void;
}

function parseEventData(raw: string): unknown {
  try {
    return JSON.parse(raw);
  } catch {
    return raw;
  }
}

function processSseBlock(block: string, callbacks: StreamCallbacks): void {
  const lines = block.split(/\r?\n/);
  let event = "message";
  const dataLines: string[] = [];

  for (const line of lines) {
    if (line.startsWith("event:")) {
      event = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trimStart());
    }
  }

  const dataRaw = dataLines.join("\n");
  const payload = parseEventData(dataRaw);

  switch (event) {
    case "session": {
      const sid = (payload as { session_id?: string })?.session_id;
      if (sid) callbacks.onSession(sid);
      break;
    }
    case "token": {
      const token = (payload as { content?: string })?.content ?? "";
      if (token) callbacks.onToken(token);
      break;
    }
    case "approval": {
      callbacks.onApproval(payload as ApprovalPayload);
      break;
    }
    case "done": {
      const done = payload as { content?: string; route?: string };
      callbacks.onDone({
        content: done?.content ?? "",
        route: done?.route ?? "",
      });
      break;
    }
    case "error": {
      const msg = (payload as { message?: string })?.message ?? "Streaming error";
      callbacks.onError(msg);
      break;
    }
    default:
      break;
  }
}

export async function streamMessage(
  message: string,
  sessionId: string | undefined,
  callbacks: StreamCallbacks,
): Promise<void> {
  const url = `/api/chat/stream?message=${encodeURIComponent(message)}&session_id=${encodeURIComponent(sessionId ?? "")}`;

  let res: Response;
  try {
    res = await fetch(url, {
      method: "GET",
      headers: {
        Accept: "text/event-stream",
      },
      cache: "no-store",
    });
  } catch {
    throw new Error("Unable to connect to streaming endpoint");
  }

  if (!res.ok || !res.body) {
    throw new Error(`Streaming API ${res.status}: ${res.statusText}`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) {
      if (buffer.trim()) {
        processSseBlock(buffer, callbacks);
      }
      break;
    }

    buffer += decoder.decode(value, { stream: true });

    // SSE events are separated by a blank line.
    let sepIndex = buffer.indexOf("\n\n");
    while (sepIndex !== -1) {
      const rawEvent = buffer.slice(0, sepIndex).trim();
      buffer = buffer.slice(sepIndex + 2);
      if (rawEvent) {
        processSseBlock(rawEvent, callbacks);
      }
      sepIndex = buffer.indexOf("\n\n");
    }
  }
}
