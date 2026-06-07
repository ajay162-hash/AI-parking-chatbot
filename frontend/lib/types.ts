// Shared TypeScript interfaces for the ParkBot chat UI

export interface ApprovalPayload {
  reservation_id: string;
  name: string;
  surname: string;
  car_number: string;
  space_id: string;
  start_time: string;
  end_time: string;
  action_required?: string;
}

export interface Message {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  timestamp: Date;
  route?: string;
  isStreaming?: boolean;
  isApproval?: boolean;
  approvalPayload?: ApprovalPayload;
}

export interface ChatResponse {
  type: "message" | "approval_required" | "error";
  content: string | null;
  route: string | null;
  approval_payload: ApprovalPayload | null;
  session_id: string;
}

export interface ApprovalResponse {
  type: string;
  content: string;
  booking_id: string | null;
}
