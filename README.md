# ReAct Agent — Powered by GPT-4o (OpenAI)

> **Zadání:** Navrhni a vytvoř agenta pomocí frameworku, který pracuje s nástroji (Tooly) a odpovídá na dotazy přes LLM.

---

## Přehled

| Položka | Volba |
|---|---|
| **Typ agenta** | ReAct (Reasoning + Acting) |
| **Framework** | Vlastní — postavený nad OpenAI Python SDK |
| **LLM** | gpt-4o (OpenAI) |
| **Jazyk** | Python 3.11+ |

---

## ReAct pattern

Agent opakuje smyčku **Reason → Act → Observe** až do finální odpovědi:

```
User query
    │
    ▼
┌─────────────────────────────────────┐
│  1. REASON                          │
│     Model přemýšlí o otázce         │
│     a rozhodne, jaký nástroj volat  │
└──────────────┬──────────────────────┘
               │ finish_reason = "tool_calls"
               ▼
┌─────────────────────────────────────┐
│  2. ACT                             │
│     Agent zavolá vybraný nástroj    │
│     (Wikipedia / Search / Calc /    │
│      Weather)                       │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  3. OBSERVE                         │
│     Výsledek nástroje se přidá do   │
│     konverzační historie            │
│     (role="tool")                   │
└──────────────┬──────────────────────┘
               │
               ▼
          Opakuj dokud
     finish_reason = "stop"
               │
               ▼
        Finální odpověď
```

OpenAI Chat Completions API přirozeně mapuje tento vzor:
- `finish_reason == "tool_calls"` → fáze ACT (spusť nástroje, pokračuj ve smyčce)
- `finish_reason == "stop"` → finální odpověď (smyčka skončí)

---

## Nástroje (Tools)

| Nástroj | Zdroj dat | API klíč? | Popis |
|---|---|---|---|
| `search_wikipedia` | Wikipedia REST API | ❌ zdarma | Encyklopedické fakty, biografie, věda |
| `web_search` | DuckDuckGo | ❌ zdarma | Aktuální zprávy, události, weby |
| `calculate` | Vlastní AST evaluátor | ❌ není třeba | Bezpečné vyhodnocení matematických výrazů |
| `get_weather` | Open-Meteo API | ❌ zdarma | Aktuální počasí pro libovolné město |

> Všechny nástroje jsou **zdarma** — žádný nevyžaduje API klíč kromě OpenAI.

---

## Struktura projektu

```
ai-agents-task-8/
├── agent/
│   ├── __init__.py
│   ├── react_agent.py          # Jádro agenta — ReAct smyčka
│   └── tools/
│       ├── __init__.py
│       ├── tool_definitions.py # Schémata pro OpenAI function calling + registr
│       ├── wikipedia_tool.py   # Vyhledávání na Wikipedii
│       ├── search_tool.py      # DuckDuckGo web search
│       ├── calculator_tool.py  # AST-based kalkulačka
│       └── weather_tool.py     # Open-Meteo počasí
├── main.py                     # CLI vstupní bod
├── requirements.txt
├── .env.example
└── README.md
```

---

## Instalace

### 1. Klonování repozitáře

```bash
git clone <repo-url>
cd ai-agents-task-8
```

### 2. Vytvoření virtuálního prostředí

```bash
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# nebo
.venv\Scripts\activate           # Windows
```

### 3. Instalace závislostí

```bash
pip install -r requirements.txt
```

### 4. Nastavení API klíče

```bash
cp .env.example .env
# Editujte .env a doplňte váš OpenAI API klíč:
# OPENAI_API_KEY=sk-...
```

API klíč získáte na [platform.openai.com/api-keys](https://platform.openai.com/api-keys).

---

## Spuštění

### Interaktivní režim (REPL)

```bash
python main.py
```

### Jeden dotaz z příkazové řádky

```bash
python main.py "Kdo byl Nikola Tesla a jaké bylo jeho počasí ve Vídni?"
```

### Demo ukázky

```bash
python main.py --demo
```

---

## Příklady dotazů

```
# Wikipedia
Kdo byl Albert Einstein?

# Počasí
Jaké je aktuální počasí v Praze?

# Kalkulačka
Kolik je 2 na 20-tou a jaký je sinus 45 stupňů?

# Multi-tool
Najdi informace o Eiffelově věži, zjisti aktuální počasí v Paříži
a spočítej, kolik dní je v 137 letech.

# Web search
Jaké jsou nejnovější zprávy o umělé inteligenci?
```

---

## Závislosti

| Balíček | Verze | Účel |
|---|---|---|
| `openai` | ≥1.0.0 | OpenAI Chat Completions API klient |
| `wikipedia-api` | ≥0.6.0 | Wikipedia vyhledávání |
| `duckduckgo-search` | ≥6.0.0 | DuckDuckGo web search |
| `requests` | ≥2.31.0 | HTTP volání (Open-Meteo, Wikipedia) |
| `python-dotenv` | ≥1.0.0 | Načtení `.env` souboru |
| `rich` | ≥13.0.0 | Formátovaný výstup v terminálu |

---

## Architektura

### `ReActAgent` ([agent/react_agent.py](agent/react_agent.py))

Třída implementující celou ReAct smyčku:

```python
agent = ReActAgent(
    model="gpt-4o",      # nebo "gpt-4o-mini", "gpt-4-turbo", …
    max_iterations=10,   # Max. počet iterací
    verbose=True,        # Výpis průběhu
)
answer = agent.run("Jaké je počasí v Brně?")
```

Klíčové části:

1. **`run(query)`** — Spustí smyčku. Při každé iteraci:
   - Zavolá `client.chat.completions.create(tools=TOOL_DEFINITIONS)`
   - Pokud `finish_reason == "tool_calls"` → spustí nástroje, přidá výsledky jako `role="tool"` zprávy
   - Pokud `finish_reason == "stop"` → vrátí finální text

2. **`_execute_tool(name, inputs)`** — Bezpečně zavolá tool funkci z `TOOL_REGISTRY`

### OpenAI Function Calling

Nástroje jsou definovány ve formátu OpenAI function calling:

```python
{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "...",
        "parameters": {
            "type": "object",
            "properties": {"location": {"type": "string"}},
            "required": ["location"],
        },
    },
}
```

Výsledky nástrojů se vrací jako zprávy s `role="tool"` obsahující `tool_call_id`.

---

## Bezpečnost kalkulačky

Výraz je parseován pomocí Pythonového `ast.parse()` a vyhodnocen vlastním `_eval_node()`, který povoluje pouze:
- Číselné konstanty
- Aritmetické operátory (+, -, \*, /, //, %, \*\*)
- Matematické funkce ze standardní knihovny (`math`)
- Konstanty `pi`, `e`, `tau`

**Žádný `eval()` na řetězci** — bezpečné před code injection.

---

## Licence

MIT
