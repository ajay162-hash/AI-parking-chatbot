# AI Parking Reservation Chatbot

> A conversational AI chatbot that lets users ask questions about a parking facility,
> check space availability, and book a parking space — with a **human approver** reviewing
> every reservation before it is confirmed.

Built with **Python**, **LangGraph**, **ChromaDB**, **Groq LLM**, and **Next.js**.
Developed across 4 progressive stages as part of the EPAM AI/ML Engineering Training Program.

---

## What Does This Project Do?

Instead of filling out a booking form, you just chat:

```
You:  Are there any EV charging spaces free tomorrow 10am to 12pm?
Bot:  Yes! Available EV spaces: B-02 (£3.50/hr), C-05 (£3.50/hr)

You:  Book B-02 — Alice Smith, plate AB12CDE
Bot:  Got it! Checking availability...
      [A human approver reviews the request]
      Reservation confirmed! Your booking ID is 3f2a1b4c-...
```

The chatbot can:

- **Answer questions** about the facility (hours, pricing, location, policies, FAQs)
- **Check availability** in real time
- **Walk you through booking** a space step by step
- **Pause for a human** to approve or decline every booking
- **Protect privacy** — emails, phone numbers, and plate numbers are hidden in all user-facing messages

---

## Project Stages

The project was built in 4 stages. Each stage adds new capabilities on top of the previous one.

| Stage | What it adds | Branch |
|---|---|---|
| **Stage 1** | RAG chatbot — answers questions using a searchable knowledge base | [`stage-1`](https://github.com/ajay162-hash/AI-parking-chatbot/tree/stage-1) |
| **Stage 2** | Conversational booking with a human approval gate | [`stage-2`](https://github.com/ajay162-hash/AI-parking-chatbot/tree/stage-2) |
| **Stage 3** | MCP server — exposes tools to external AI agents | [`stage-3`](https://github.com/ajay162-hash/AI-parking-chatbot/tree/stage-3) |
| **Stage 4** | Supervisor — one entry point that routes all intents automatically | [`stage-4`](https://github.com/ajay162-hash/AI-parking-chatbot/tree/stage-4) |

Each branch has its own detailed README for that stage.

---

## How the System Works (Big Picture)

```
Your message
      |
      v
 Supervisor  <-- routes your message to the right place
      |
      |-- "What are the hours?"  -->  RAG Agent  --> searches knowledge base --> Groq answers
      |
      |-- "Book me a space"      -->  HITL Agent --> collects your details
      |                                              checks real availability
      |                                              pauses for human approval
      |                                              saves confirmed booking
      |
      `-- "Which spaces are free?" --> MCP Tools --> queries database directly
```

---

## Tech Stack

| What | Technology | Why |
|---|---|---|
| Language | Python 3.11+ | Core application language |
| AI / LLM | Groq API — `llama-3.3-70b-versatile` | Fast, free large language model |
| Embeddings | `all-MiniLM-L6-v2` | Converts text to numbers for semantic search (runs locally) |
| Vector database | ChromaDB | Stores the knowledge base for fast similarity search |
| Relational database | SQLite | Stores parking spaces and reservations |
| Agent framework | LangGraph + LangChain | Builds multi-step conversation workflows |
| Privacy | Regex PII filter | Removes emails, phones, IDs from all user-facing output |
| Agent protocol | MCP (FastMCP) | Lets external AI tools call the parking system |
| Frontend | Next.js + TypeScript | Browser-based chat interface |
| Testing | pytest | 495+ automated tests covering every component |

---

## Before You Start — Requirements

- **Python 3.11 or higher** — [python.org/downloads](https://www.python.org/downloads/)
- **Node.js 18+** — only if you want the browser chat UI — [nodejs.org](https://nodejs.org/)
- **A free Groq API key** — [console.groq.com](https://console.groq.com) (no credit card required)
- **Git** — to clone the repository

---

## Setup Guide

Follow these steps in order. Each step only needs to be done once.

### 1. Clone the repository

```bash
git clone https://github.com/ajay162-hash/AI-parking-chatbot.git
cd AI-parking-chatbot
```

### 2. Create a virtual environment

A virtual environment keeps this project's packages separate from the rest of your computer.

```bash
python -m venv .venv
```

Activate it:

```bash
# Windows (PowerShell or Command Prompt):
.venv\Scripts\activate

# Mac / Linux:
source .venv/bin/activate
```

You should see `(.venv)` appear at the start of your terminal prompt. Keep it active for all the commands below.

### 3. Install Python packages

```bash
pip install -r requirements.txt
```

> First-time install takes 2–5 minutes. It downloads the sentence-transformer model (~80 MB). This only happens once.

### 4. Add your Groq API key

```bash
# Windows:
copy .env.example .env

# Mac / Linux:
cp .env.example .env
```

Open `.env` in any text editor. Find this line and replace the placeholder:

```
GROQ_API_KEY=your-actual-key-here
```

Get your key: [console.groq.com](https://console.groq.com) → **API Keys** → **Create API Key**

> Never share this key or commit it to Git. The `.env` file is already excluded by `.gitignore`.

### 5. Set up the databases

Run these two commands once to populate the databases with sample data:

```bash
# Create 10 sample parking spaces in SQLite
python scripts/seed_sqlite.py

# Load 27 knowledge-base documents into ChromaDB
python scripts/seed_vector_db.py
```

Expected output:

```
Seeded 10 parking spaces into SQLite.
Seeded 27 documents into ChromaDB.
```

**Setup is complete.** You can now run the chatbot.

---

## Running the Chatbot

### Option 1 — Simple Command-Line Chat

The quickest way to try the chatbot:

```bash
python -m parking_chatbot.chat
```

Example:

```
You: What are your opening hours?
Bot: Monday to Friday 06:00–22:00, Saturday 07:00–20:00 ...

You: How much does it cost?
Bot: Standard spaces £2.50/hr, EV charging £3.50/hr ...

You: I want to book a space
Bot: Great! What is your first name?
```

Press `Ctrl + C` to exit.

### Option 2 — Booking Demo (with Human Approval)

See the full booking flow including the human approval step:

```bash
# Booking gets approved:
python hitl_demo.py --path approve

# Booking is refused, then the user retries successfully:
python hitl_demo.py --path refuse_then_retry
```

### Option 3 — Browser Chat Interface

**Terminal 1** — start the backend API:

```bash
uvicorn api.main:app --reload --port 8000
```

**Terminal 2** — start the frontend:

```bash
cd frontend
npm install     # first time only — takes ~1 minute
npm run dev
```

Open **http://localhost:3000** in your browser. You will see the chat interface.

> Keep both terminals running while using the browser chat.

### Option 4 — MCP Server Demo

Shows all 4 MCP tools being called:

```bash
python mcp_demo.py
```

### Option 5 — Multi-Agent Supervisor Demo

Demonstrates all routing paths through the supervisor:

```bash
python supervisor_demo.py --path info             # information question → RAG
python supervisor_demo.py --path lookup           # availability lookup → MCP tool
python supervisor_demo.py --path approve          # full booking → HITL → approve
python supervisor_demo.py --path refuse_then_retry # booking → refuse → retry → approve
```

---

## Running the Tests

```bash
# Run all tests (about 60–90 seconds):
pytest -q

# Run tests for one specific area:
pytest tests/test_retriever.py -v          # knowledge base search
pytest tests/test_pii_filter.py -v         # privacy filter
pytest tests/test_hitl_graph.py -v         # booking workflow
pytest tests/test_mcp_tools.py -v          # MCP tools
pytest tests/test_supervisor_routing.py -v # routing logic
```

All tests should pass with 0 failures.

---

## Project Structure

```
AI-parking-chatbot/
|
+-- .env.example           <-- Copy this to .env and add your Groq key
+-- requirements.txt       <-- Python package list
+-- pyproject.toml         <-- Package configuration
|
+-- api/
|   `-- main.py            <-- FastAPI backend for the browser chat
|
+-- frontend/              <-- Next.js browser chat interface
|   +-- app/page.tsx       <-- Main chat page
|   `-- package.json
|
+-- data/
|   +-- static/            <-- 27 knowledge base documents (hours, pricing, location...)
|   +-- dynamic/           <-- parking.db created here when you run seed_sqlite.py
|   `-- chroma/            <-- ChromaDB files created here when you run seed_vector_db.py
|
+-- scripts/
|   +-- seed_sqlite.py     <-- Populates parking spaces
|   `-- seed_vector_db.py  <-- Loads knowledge base into ChromaDB
|
+-- src/parking_chatbot/
|   +-- config.py          <-- App settings (reads from .env)
|   +-- models.py          <-- Data models: ParkingSpace, Reservation, UserDetails
|   +-- chat.py            <-- Command-line chat loop
|   |
|   +-- rag/               <-- Stage 1: text search (embeddings + retrieval)
|   +-- agent/             <-- Stage 1: basic RAG chatbot
|   +-- db/                <-- Database helpers (SQLite + ChromaDB)
|   +-- guardrails/        <-- Privacy filter
|   +-- evaluation/        <-- RAG quality measurement
|   |
|   +-- hitl/              <-- Stage 2: booking workflow + human approval
|   +-- mcp/               <-- Stage 3: MCP server
|   `-- supervisor/        <-- Stage 4: routing supervisor
|
+-- tests/                 <-- 495+ automated tests
+-- hitl_demo.py           <-- Stage 2 demo
+-- mcp_demo.py            <-- Stage 3 demo
`-- supervisor_demo.py     <-- Stage 4 demo
```

---

## How Human Approval Works

Every booking goes through this flow before anything is saved:

```
1. User chats with the bot and provides:
   - First name and surname
   - Car plate number
   - Which parking space they want
   - Start and end time

2. Bot checks that the space is actually free for that time

3. PAUSE -- the bot interrupts and waits for a human to review

4. Human approver sees the full unredacted booking details
   and decides: APPROVE or REFUSE

5a. Approved --> booking saved to database, user gets confirmation
5b. Refused  --> user is notified and can try again with different details
```

In the demos, the approver decision is simulated automatically. In a real deployment,
a parking attendant or admin would make the decision.

---

## Common Problems and Solutions

| Problem | What to do |
|---|---|
| `GROQ_API_KEY not set` or similar error | You haven't created `.env` yet — follow Step 4 in Setup |
| `ModuleNotFoundError: parking_chatbot` | Run `pip install -r requirements.txt` with your venv active |
| `No such file: parking.db` | Run `python scripts/seed_sqlite.py` first |
| `ChromaDB collection is empty` | Run `python scripts/seed_vector_db.py` first |
| `Rate limit` error from Groq | Wait about 60 seconds — the free Groq tier has limits |
| `npm: command not found` | Install Node.js from [nodejs.org](https://nodejs.org) |
| Port 8000 already in use | `uvicorn api.main:app --port 8001` (then update the frontend `.env.local`) |
| Port 3000 already in use | Next.js will automatically try port 3001 — check your terminal |

---

*Built as part of the EPAM AI/ML Engineering Training Program.*
