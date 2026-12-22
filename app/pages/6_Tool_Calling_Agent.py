import sys, json, html, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
from common import env, ui, llm, tools  # noqa: E402

import streamlit as st  # noqa: E402

ui.setup("Lab 6 · Tool-Calling Agent", "🛠")
ui.hero(6, "Simple LLM Interface and a Basic Tool-Calling Agent",
        "First, chat with a plain LLM and see where it fails: arithmetic, today's date, facts it can't know. "
        "Then give the same LLM <b>tools</b>. It decides which function to call and with what arguments, reads "
        "the result and answers. Every step is shown.",
        ["Ollama · Qwen2.5-3B", "Native function calling", "7 offline tools", "ReAct-style loop"])
ACC = "#ef4444"

ui.section("Agent block diagram", "", ACC)
ui.flow([("User query", "chat input", "#64748b"), ("LLM (brain)", "reasons + picks tool", ACC),
         ("Tool call", "name + JSON args", "#f59e0b"), ("Tool executes", "Python function", "#06b6d4"),
         ("Observation", "result → LLM", "#a855f7"), ("Loop ≤ 5", "until no more calls", "#64748b"),
         ("Final answer", "to user", "#22c55e")], ACC)

SYSTEM = ("You are a helpful lab assistant agent. Use the provided tools whenever they help: ALWAYS use calculator "
          "for arithmetic, get_datetime for anything about today/now, unit_converter for conversions and "
          "search_knowledge_base for AI concepts. After receiving tool results, answer concisely and mention the tool used.")

with st.sidebar:
    st.markdown("#### 🧰 Tools available")
    enabled = [n for n in tools.TOOLS if st.checkbox(n, True, key=f"tool_{n}")]
    max_steps = st.slider("Max reasoning steps", 1, 8, 5)

tab_agent, tab_plain, tab_code = st.tabs(["🤖 Tool-calling agent", "💬 Plain LLM interface", "🧾 Tool definitions"])

EXAMPLES = ["What is 17.5% of 48,250 plus the square root of 1764?",
            "What day is it today, and how many days are left until 31 December?",
            "Convert 98.6 Fahrenheit to Celsius and 5 miles to kilometres.",
            "Search the knowledge base: what is the reparameterization trick in a VAE?",
            "Save a note titled 'Viva' saying 'Revise KL divergence and RAG'. Then list all my notes."]


def run_agent(question, box):
    msgs = [{"role": "system", "content": SYSTEM}] + st.session_state.agent_msgs + [{"role": "user", "content": question}]
    schemas = [tools.TOOLS[n][1] for n in enabled]
    trace = []
    for step in range(1, max_steps + 1):
        t0 = time.perf_counter()
        r = llm.chat(msgs, tools=schemas, options={"temperature": 0})
        m = r["message"]
        calls = m.get("tool_calls") or []
        if not calls:
            return m.get("content", ""), trace
        msgs.append(m)
        for c in calls:
            name, args = c["function"]["name"], c["function"].get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args or "{}")
            result = tools.call(name, args) if name in enabled else {"error": f"tool {name} is disabled"}
            trace.append((step, name, args, result, time.perf_counter() - t0))
            box.markdown(f'<div class="trace" style="--accent:#f59e0b"><b>Step {step} · 🔧 {name}</b>'
                         f'<br><code>{html.escape(json.dumps(args))}</code><br>'
                         f'<span style="color:#86efac">→ {html.escape(json.dumps(result)[:400])}</span></div>',
                         unsafe_allow_html=True)
            msgs.append({"role": "tool", "content": json.dumps(result), "tool_name": name})
    return "Stopped: reached the maximum number of steps.", trace


with tab_agent:
    if "agent_msgs" not in st.session_state:
        st.session_state.agent_msgs, st.session_state.agent_traces = [], []
    cols = st.columns(len(EXAMPLES))
    clicked = None
    for c, ex in zip(cols, EXAMPLES):
        if c.button(ex[:38] + "…", help=ex, width="stretch"):
            clicked = ex
    for i, m in enumerate(st.session_state.agent_msgs):
        with st.chat_message(m["role"], avatar="🧑‍🎓" if m["role"] == "user" else "🤖"):
            if m["role"] == "assistant":
                for step, name, args, result, _ in st.session_state.agent_traces[i // 2]:
                    st.markdown(f'<div class="trace" style="--accent:#f59e0b"><b>Step {step} · 🔧 {name}</b> '
                                f'<code>{html.escape(json.dumps(args))}</code><br><span style="color:#86efac">→ '
                                f'{html.escape(json.dumps(result)[:400])}</span></div>', unsafe_allow_html=True)
            st.markdown(m["content"])
    q = st.chat_input("Ask the agent something that needs a tool…") or clicked
    if q and ui.need_ollama(env.DEFAULT_LLM):
        with st.chat_message("user", avatar="🧑‍🎓"):
            st.markdown(q)
        with st.chat_message("assistant", avatar="🤖"):
            box = st.container()
            with st.spinner("Thinking…"):
                ans, trace = run_agent(q, box)
            st.markdown(ans)
            if not trace:
                st.caption("No tool was needed. The LLM answered directly.")
        st.session_state.agent_msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]
        st.session_state.agent_traces.append(trace)
    if st.session_state.agent_msgs and st.button("🗑 Clear conversation"):
        st.session_state.agent_msgs, st.session_state.agent_traces = [], []
        st.rerun()

with tab_plain:
    st.markdown("The **same LLM with no tools**. Ask the same questions and compare: it guesses the date, "
                "gets long arithmetic wrong and can't save anything.")
    if "plain" not in st.session_state:
        st.session_state.plain = []
    for m in st.session_state.plain:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    q2 = st.chat_input("Chat with the plain LLM…", key="plain_in")
    if q2 and ui.need_ollama(env.DEFAULT_LLM):
        st.session_state.plain.append({"role": "user", "content": q2})
        with st.chat_message("user"):
            st.markdown(q2)
        with st.chat_message("assistant"):
            out = st.write_stream(llm.chat_stream(st.session_state.plain, options={"temperature": 0.3}))
        st.session_state.plain.append({"role": "assistant", "content": out})

with tab_code:
    st.markdown("Each tool is an ordinary Python function plus a **JSON schema**. The schema is all the LLM sees: "
                "the name, description and parameters.")
    for n, (_, schema) in tools.TOOLS.items():
        with st.expander(f"🔧 {n}"):
            st.json(schema)
    st.code('''# the agent loop (simplified)
while True:
    reply = llm.chat(messages, tools=tool_schemas)
    if not reply.tool_calls:          # model is done
        return reply.content
    for call in reply.tool_calls:     # model asked for tools
        result = TOOLS[call.name](**call.arguments)
        messages.append({"role": "tool", "content": json.dumps(result)})''', language="python")

ui.theory("""
**Agentic AI:** AI systems that pursue a goal by **planning, taking actions with tools and observing results** in a loop. They do more than generate a single response.

**Basic components of an AI agent**
1. **LLM (brain):** understands the request and decides what to do next.
2. **Tools / actions:** functions, APIs, databases, search, calculators.
3. **Instructions (system prompt):** the agent's role, rules and when to use each tool.
4. **Memory:** the conversation history and stored notes.
5. **Orchestration loop:** call the LLM, execute tool calls, feed observations back, and repeat until done.

**Tool calling (function calling):** the LLM outputs structured JSON such as `{"name": "calculator", "arguments": {"expression": "..."}}` instead of text. The application runs the function and returns the result as a `tool` message.

**Tools in this assignment:** calculator, get_datetime, unit_converter, search_knowledge_base (offline encyclopedia), save_note, list_notes, text_statistics.

**Why is Langflow useful?** It is a visual, drag-and-drop builder. You can wire LLMs, tools, memory and vector stores without code, test them in a playground and export them as JSON or an API. `START_LANGFLOW.bat` opens the same agent built in Langflow (`langflow_flows/`).
""")
