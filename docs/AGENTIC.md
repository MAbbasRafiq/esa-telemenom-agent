
*'How many anomalies yesterday?'* to the Monitor agent."

```jsonc
POST https://api.groq.com/openai/v1/chat/completions
{
  "model": "openai/gpt-oss-20b",
  "temperature": 0,
  "messages": [
    { "role": "system",
      "content": "You are the Monitor specialist of a satellite anomaly monitoring assistant (ESA Mission1 telemetry, Telemanom model).\nYou use the live monitor tools: query_anomalies, explain_event, system_status, daily_summary.\n- \"How many / when / ...\" → query_anomalies with ONE period argument ...\n...\nCurrent mission time: 2010-06-22 14:05 (Tuesday). 'Today' means 2010-06-22, 'yesterday' means 2010-06-21; all times are mission time.\nAnswer ONLY from tool results. Do not invent numbers, times or physical root causes.\n..." },
    { "role": "user", "content": "How many anomalies yesterday?" }
  ],
  "tools": [
    { "type": "function",
      "function": {
        "name": "query_anomalies",
        "description": "Count and list anomalies the live monitor detected, for a day, a time range or the last N hours (mission time), ...",
        "parameters": {
          "type": "object",
          "properties": {
            "day":        { "type": "string", "description": "One mission day: 'today', 'yesterday', '3 days ago' or YYYY-MM-DD." },
            "start":      { "type": "string", "description": "Period start, YYYY-MM-DD HH:MM (mission time)." },
            "last_hours": { "type": "number", "description": "The last N hours up to the mission clock." },
            "channel":    { "type": "string", "description": "Only events on this channel, e.g. '17'." },
            "min_severity": { "type": "string", "description": "low | medium | high ..." }
            // ... (simplified)
          }
        }
      }
    },
    { "type": "function", "function": { "name": "explain_event", ... } },
    { "type": "function", "function": { "name": "system_status", ... } },
    { "type": "function", "function": { "name": "daily_summary", ... } }
  ]
}
```

1. **The tools are just JSON descriptions.**

---

## Session 2: Tool calling (function calling)

The LLM's reply to the payload above:

```jsonc
{ "role": "assistant",
  "content": null,
  "tool_calls": [
    { "id": "call_7a1",
      "type": "function",
      "function": { "name": "query_anomalies",
                    "arguments": "{\"day\": \"yesterday\"}" } }
  ] }
```



### 2.2 How the model decides (an honest explanation)



What goes back to the LLM:

```jsonc
{ "role": "tool",
  "tool_call_id": "call_7a1",
  "content": "Mission time now: 2010-06-22 14:05 (Tuesday). ...\nPeriod: 2010-06-21 (Monday).\nFilters: none (all channels, all severities).\nMonitored: the whole period (100%).\nAnomalies that started in this period: 7 (high 1, medium 2, low 4).\n| Event | Start | End | Duration | Severity | Channels | Subsystems |\n|---|---|---|---|---|---|---|\n| #181 | 2010-06-21 02:10 | ... " }
```

Then the LLM is called **again**, with all previous messages plus this tool result, and this  
time it writes the final answer in plain words.



---

## Session 3: The agent loop (ReAct), written by hand

  


```python
messages = [
    {"role": "system", "content": system_prompt(...)},
    {"role": "user",   "content": question},
]
for _ in range(8):                                  # safety cap: never loop forever
    resp = client.chat.completions.create(
        model=model_name, messages=messages,
        tools=TOOLS_SPEC, tool_choice="auto")       # TOOLS_SPEC: JSON schemas (agent/tools.py:324)
    msg = resp.choices[0].message
    messages.append(msg)                            # remember what the LLM said

    if msg.tool_calls:                              # LLM wants to ACT
        for call in msg.tool_calls:
            args = json.loads(call.function.arguments)
            result = dispatch_tool(call.function.name, args)   # agent/tools.py:397
            messages.append({"role": "tool",
                             "tool_call_id": call.id,
                             "content": result})    # OBSERVATION goes back in
        continue                                    # ask the LLM again

    return msg.content                              # no tool call → final answer
```



```
        ┌──────────────────────────────┐
        │  messages = [system, user]   │
        └──────────────┬───────────────┘
                       ▼
            ┌─────────────────────┐
     ┌────► │   CALL THE LLM      │  (Reason)
     │      └──────────┬──────────┘
     │                 ▼
     │        tool_calls in reply?
     │         │ yes           │ no
     │         ▼               ▼
     │  ┌──────────────┐   ┌──────────────┐
     │  │ run tool(s)  │   │ FINAL ANSWER │
     │  │  (Act)       │   └──────────────┘
     │  └──────┬───────┘
     │         ▼
     │  append tool result (Observation)
     └─────────┘
```

---

## Session 4: LangChain, the building blocks

  
"LangChain is a library of standard building blocks so you don't rewrite the same plumbing:  
message classes, a common LLM interface, and tools generated from Python functions."

| Hand-written                          | LangChain version                                              | File |
| ------------------------------------- | -------------------------------------------------------------- | ---- |
| `{"role": "user", ...}` dicts         | `HumanMessage`, `AIMessage`, `ToolMessage`, `SystemMessage`    |      |
| `OpenAI(...).chat.completions.create` | `ChatOpenAI(...)`                                              |      |
| Hand-written JSON in `TOOLS_SPEC`     | `StructuredTool.from_function(..., args_schema=PydanticModel)` |      |
| `dispatch_tool` `if` chain            | LangChain calls the right function by name                     |      |
| Parse JSON reply by hand              | `llm.with_structured_output(RouteDecision)`                    |      |



---

## Session 5: LangGraph, state, nodes and edges

  
"The loop in Session 3 is fine for one agent. But what if you want: first a router, then one  
of two specialists, then a checker, plus saved memory? Writing that with `if`s and `while`s
gets messy. **LangGraph** lets you draw it as a graph:

- **State:** a shared dictionary that flows through the graph.
- **Nodes:** functions that read the state and return updates.
- **Edges:** which node runs next. They can be fixed or conditional."

### 5.1 The state

 `agent/multi_agent.py:44`

```python
class AgentState(TypedDict):
    messages:   Annotated[Sequence[BaseMessage], add_messages]   # the conversation
    route:      str                                              # "knowledge" | "monitor"
    unverified: list[str]                                        # numbers the verifier flagged
```

  
"`Annotated[..., add_messages]` is a **reducer**. When a node returns
`{"messages": [new_msg]}`, LangGraph **appends** it instead of replacing the list. For
`route` there is no reducer, so a new value simply overwrites the old one."

### 5.2 Nodes and edges

📂  `agent/multi_agent.py:244`

```python
builder = StateGraph(AgentState)
builder.add_node("router",    router_node)
builder.add_node("knowledge", knowledge_agent)     # itself a whole ReAct agent!
builder.add_node("monitor",   monitor_agent)       # itself a whole ReAct agent!
builder.add_node("verifier",  verifier_node)

builder.add_edge(START, "router")
builder.add_conditional_edges("router", route_edge, {"knowledge": "knowledge",
                                                     "monitor":   "monitor"})
builder.add_edge("knowledge", "verifier")
builder.add_edge("monitor",   "verifier")
builder.add_edge("verifier",  END)

graph = builder.compile(checkpointer=checkpointer)
```

```
                ┌───────┐
                │ START │
                └───┬───┘
                    ▼
              ┌──────────┐   route_edge(state) reads state["route"]
              │  router  │──────────────┬──────────────────┐
              └──────────┘              │                  │
                               "knowledge"            "monitor"
                                        ▼                  ▼
                           ┌────────────────────┐ ┌────────────────────┐
                           │  knowledge agent   │ │   monitor agent    │
                           │  (ReAct sub-graph) │ │  (ReAct sub-graph) │
                           └─────────┬──────────┘ └─────────┬──────────┘
                                     └──────────┬───────────┘
                                                ▼
                                         ┌────────────┐
                                         │  verifier  │  (pure Python)
                                         └─────┬──────┘
                                               ▼
                                            ┌─────┐
                                            │ END │
                                            └─────┘
```

### 5.3 `create_react_agent`: Session 3's loop as a graph

📂 `agent/multi_agent.py:193`

```python
monitor_agent = create_react_agent(
    model=llm,
    tools=[by_name[n] for n in MONITOR_TOOL_NAMES],   # only the 4 monitor tools
    prompt=_prompt_for("Monitor", MONITOR_RULES),     # system prompt builder
    name="monitor_agent",
)
```


"`create_react_agent` is a ready-made graph that is *exactly* the hand-written loop from
Session 3."

```
   create_react_agent internally:

      ┌─────────────┐   last message has tool_calls?   ┌─────────────┐
 ───► │ agent (LLM) │ ───────────── yes ─────────────► │ tools       │
      └──────┬──────┘                                  │ (ToolNode)  │
             │ no                                      └──────┬──────┘
             ▼                                                │
           (end)  ◄───────── loops back to agent ─────────────┘
```


"So our big graph contains two small graphs. A graph used as a node is called a
**sub-graph**. That nesting is the core idea behind multi-agent systems in LangGraph."

### 5.4 Running the graph



```python
for state in graph.stream({"messages": [HumanMessage(content=question)]},
                          config={"configurable": {"thread_id": thread_id},
                                  "recursion_limit": 24},
                          stream_mode="values"):
    ...   # each step yields the full state → used for live progress in the UI
```

  
"We only pass the **new** question. The checkpointer loads the earlier messages of this
`thread_id` and `add_messages` appends the new one. `stream` gives us the state after each
step, so the UI can show 'Router → Monitor agent', 'Tool: query_anomalies', 'Writing
answer…' live."

---

## Session 6: Multi-agent systems

### 6.2 The pattern used here: Router → Specialist → Verifier



| Agent     | Type                            | Tools                                                                | Rules                                                             | File |
| --------- | ------------------------------- | -------------------------------------------------------------------- | ----------------------------------------------------------------- | ---- |
| Router    | One LLM call, structured output | none                                                                 | "Questions with a day, a time, 'today' or event # → monitor"      |      |
| Knowledge | ReAct agent                     | `retrieve_knowledge`, `lookup_channels`, `lookup_anomaly_types`      | cite sources, don't fill gaps from memory, never report counts    |      |
| Monitor   | ReAct agent                     | `query_anomalies`, `explain_event`, `system_status`, `daily_summary` | quote counts exactly, state the period, never claim a cause       |      |
| Verifier  | **Not an LLM**, plain Python    | none                                                                 | every number in the answer must appear in this turn's tool output |      |





---

## Session 9: Full system architecture

```
┌────────────────────────────── React UI (frontend/, Vite, port 5180) ──────────────────────────────┐
│  MonitorView (live tiles, chart, events)   AssistantView (chat)        KnowledgeView (docs)       │
│        │ SSE /monitor/stream                    │ POST /agent/jobs        │ /knowledge/docs        │
│        │                                        │ GET /agent/jobs/{id}    │                        │
└────────┼────────────────────────────────────────┼─────────────────────────┼────────────────────────┘
         ▼                                        ▼                         ▼
┌──────────────────────────────────────── FastAPI (api/, port 8100) ────────────────────────────────┐
│ monitor_routes.py          main.py + jobs.py (ThreadPool, 1 worker)      knowledge_routes.py      │
└────────┬─────────────────────────────────────────┬────────────────────────────┬───────────────────┘
         │                                         ▼                            │
         │                        ┌──────── agent/ (LangGraph) ────────┐        │
         │                        │ graph.py  → multi_agent.py         │        │
         │                        │   router → knowledge|monitor →     │        │
         │                        │   verifier                         │        │
         │                        │ lc_tools.py (LangChain tools)      │        │
         │                        │   ├ monitor_tools.py ──────────────┼──┐     │
         │                        │   ├ lookup_tools.py (CSV tables)   │  │     │
         │                        │   └ tools.py → rag/query.py ───────┼──┼──┐  │
         │                        │ checkpoints / sessions / runs.jsonl│  │  │  │
         │                        └────────────────────────────────────┘  │  │  │
         ▼                                                                │  │  ▼
┌──── monitor/ (background thread, no LLM) ─────┐                         │  │ ┌── rag/ ─────────────┐
│ source.py   replay CSV as a stream            │                         │  │ │ documents → chunks  │
│ detector.py online Telemanom (LSTM forecast)  │                         │  └►│ MiniLM + FAISS      │
│ threshold.py streaming dynamic threshold      │                         │    │ kb.py re-index      │
│ events.py   alarms → events + severity        │                         │    └─────────────────────┘
│ store.py    SQLite: data/monitor.sqlite ◄─────┼─────────────────────────┘
│ digest.py   daily digest at mission midnight  │      (access.py hands tools the store + mission clock)
└───────────────────────────────────────────────┘
          ▲
          │ model/model.h5 (lab-trained Telemanom weights)
```

10.1 ++Guardrails++ used in this project

| Risk | Guardrail | Where |
|---|---|---|
| LLM invents numbers | "Answer ONLY from tool results" + verifier | `multi_agent.py:67`, `verify.py` |
| LLM invents physical causes | rules: "never claim a cause", anonymised subsystems | `MONITOR_RULES`, `KNOWLEDGE_RULES` |
| "No anomalies" when not monitored | tools print coverage | `monitor_tools.py:175` |
| Wrong meaning of "today" | mission clock in prompt + tool header | `monitor_tools.py:235,474` |
| Infinite loops | `recursion_limit=24` | `graph.py:212` |
| Router failure | keyword fallback | `multi_agent.py:148` |
| Tool crash kills chat | errors returned as text | `lc_tools.py:78` |
| Context overflow / rate limits | observation trimmed to 3500 chars, retries | `lc_tools.py:24`, `graph.py:61` |
| Wrong agent uses wrong tool | each specialist gets only its own tools | `multi_agent.py:195,201` |
| Ground-truth leakage | labels never shown to the assistant | `MONITOR_RULES` line 122 |

| Concept | One-line meaning | In this project |
|---|---|---|
| LLM | text-in, text-out model behind an API | `ChatOpenAI`, `graph.py:55` |
| System prompt | developer rules sent on every call | `_prompt_for`, `multi_agent.py:74` |
| Tool / function | a program the LLM may ask to run | `lc_tools.py:120` |
| Tool schema | JSON description of a tool's inputs | Pydantic `*Args` classes, `lc_tools.py:38-75` |
| Tool call | LLM reply naming a tool + JSON args | `AIMessage.tool_calls` |
| Observation | tool result sent back to the LLM | `ToolMessage` |
| Agent | LLM + tools + loop until done | `create_react_agent`, `multi_agent.py:193` |
| ReAct | Reason → Act → Observe → repeat | hand-written loop, commit `ccb5eaa` |
| Structured output | LLM forced to fill a schema | `RouteDecision`, `multi_agent.py:51` |
| Multi-agent | several specialised agents, coordinated | router + 2 specialists + verifier |
| Router / supervisor | picks which agent handles a task | `router_node`, `multi_agent.py:208` |
| LangChain | building blocks: messages, models, tools | `langchain_core`, `langchain_openai` |
| LangGraph | state machine / graph to orchestrate agents | `StateGraph`, `multi_agent.py:244` |
| State + reducer | shared dict; how updates merge | `AgentState`, `add_messages` |
| Conditional edge | next node chosen at runtime | `add_conditional_edges`, line 251 |
| Sub-graph | a graph used as a node | the two ReAct agents |
| Checkpointer / memory | saves state per thread_id | `SqliteSaver`, `graph.py:31` |
| RAG | retrieve documents, then generate | `rag/`, `retrieve_knowledge` |
| Embedding | text → vector of numbers for similarity | MiniLM, `rag/query.py:28` |
| Vector index | fast nearest-neighbour search | FAISS `IndexFlatIP` |
| Grounding | answer must come from sources | rules + `verify.py` |
| Guardrail | code that limits what can go wrong | Session 10.1 table |
| Observability | log of every turn | `runlog.py`, `data/runs.jsonl` |
