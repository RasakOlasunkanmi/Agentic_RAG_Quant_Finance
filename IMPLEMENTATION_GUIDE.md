# Agentic RAG for Quantitative Finance: Implementation Guide

## Overview

This notebook implements a complete agentic RAG system specifically designed for quantitative finance/trading. It builds on your Nigerian tax system foundation but adds 7 critical missing pieces that enable true *agentic* behavior: knowledge retrieval + empirical validation + iterative refinement.

---

## The 7 Missing Pieces (With Justification)

### 1. **Market Regime Tracker** ⭐ CRITICAL

**Location in Notebook:** Section 2

**What It Does:**
- Tracks current volatility, liquidity, trend, and time-of-day
- Provides contextual information to the agent about market state

**Why It's Essential:**
Your tax system treats all documents as equally relevant (laws don't change). In finance, *context matters hugely*:
- A paper titled "Mean Reversion in Equities" calibrated during calm 2014-2018 will be wrong during a crisis
- Papers assuming "normal distribution" are dangerous when VIX spikes
- A momentum strategy may work intraday but fail overnight

The agent needs to know: "We're in extreme volatility → prefer papers that were tested during crises or explicitly mention limitations."

**Code Pattern:**
```python
regime = MarketRegimeTracker()
context = regime.get_regime_context()  # Passed to LLM for informed decisions
```

**In Production:**
Replace the simulated regime detector with real data feeds (VIX, realized vol, liquidity metrics).

---

### 2. **Financial Document Processor** ⭐ CRITICAL

**Location in Notebook:** Section 3

**What It Does:**
- Auto-classifies documents (academic paper vs. whitepaper vs. technical doc vs. research note)
- Extracts and enriches metadata: publication date, author, data period, key assumptions, whether it has caveats
- Flags data freshness (recent/moderate/stale)

**Why It's Essential:**
Your tax loader treats all PDFs identically. In quant finance, different document types have different trust/applicability levels:

| Type | Trust Level | Use Case | Warning |
|------|-------------|----------|---------|
| Academic Paper | High | Understanding theory | May use outdated data (2010-2015) |
| Whitepaper | High if recent | Implementation guide | Check assumptions |
| Technical Doc | Very High | Code/API reference | Parameter values may be stale |
| Research Note | Medium | Market insights | No peer review |

A paper that claims "Calibrated on 2008-2010 crisis data" should NOT be trusted for a 2024 calm-market strategy.

**Code Pattern:**
```python
processor = FinancialDocumentProcessor()
docs = processor.load_from_directory("./financial_docs")
# Each doc now has: document_type, data_period, data_freshness, key_assumptions, has_caveats
```

**In Production:**
- Use LLM to extract assumptions from first pages (better than regex)
- Parse PDF metadata (authors, dates) directly
- Add domain tagging (equities/rates/fx/commodities/crypto)

---

### 3. **Intelligent Chunking with Structure Preservation** ⭐ CRITICAL

**Location in Notebook:** Section 4

**What It Does:**
- Detects and preserves mathematical equations, code blocks, and parameter tables
- Avoids splitting semantic units that should stay together

**Why It's Essential:**
Splitting a volatility model equation across chunks is dangerous:

```
WRONG (Split across chunks):
Chunk A: "The GARCH(1,1) model: σ_t² = ω + α·ε_{t-1}² + β·σ_{t-1}² where..."
[... other content ...]
Chunk B: "ω=0.0000048, α=0.086, β=0.899 are the optimal parameters for"

→ Agent retrieves Chunk A but not Chunk B
→ Model equation without parameters = worthless
```

**Code Pattern:**
```python
chunker = FinancialTextChunker(
    chunk_size=800,
    preserve_equations=True,  # Don't split $ ... $ or $$ ... $$
    preserve_tables=True      # Don't split parameter tables
)
doc_chunks = chunker.chunk_documents(documents)
```

**In Production:**
- Detect TeX equations automatically
- Preserve code blocks (indented or triple-backtick)
- Keep parameter definition tables together

---

### 4. **Regime-Aware Vector Store with Smart Filtering** ⭐ CRITICAL

**Location in Notebook:** Section 5

**What It Does:**
- Standard similarity search returns top-k by semantic relevance
- This wrapper adds post-retrieval filtering based on current market regime
- Scores documents by "applicability to current conditions"

**Why It's Essential:**
Similar semantic content ≠ equally applicable:

```python
Query: "How do I forecast volatility?"
Standard vector store returns:
  1. "GARCH for Crisis Prediction" (2009, Sharpe=0.8 in crisis)
  2. "GARCH for Normal Markets" (2019, Sharpe=0.3 normally)

Current regime: EXTREME volatility

Regime-aware filtering scores:
  1. compat_score = 1.1 (crisis paper, high vol is match)
  2. compat_score = 0.5 (normal-market paper, penalized in high vol)

Result: Return doc 1 first
```

**Code Pattern:**
```python
class RegimeAwareRetriever:
    def _compute_regime_compatibility_score(self, doc_metadata, regime):
        # Penalize stale papers in stress
        # Penalize normal-distribution assumptions in high vol
        # Boost papers with explicit caveats during stress
        return score  # 0-1

    def retrieve(self, query, regime_aware=True):
        # Standard semantic search → regime scoring → sorted results
```

**In Production:**
- Learn regime compatibility weights from backtesting (papers that work in each regime)
- Add human feedback: "This paper was helpful/not helpful in regime X"

---

### 5. **Backtesting Tool (Closes the Knowledge→Validation Loop)** ⭐ CRITICAL

**Location in Notebook:** Section 6

**What It Does:**
- Implements a simple backtester for mean reversion and momentum strategies
- Computes: total return, Sharpe ratio, max drawdown, win rate, num trades

**Why It's Essential:**
This is the **core difference** between passive RAG and agentic RAG:

```
Passive RAG: "Here's a paper on mean reversion"
Agentic RAG: "Paper claims mean reversion works. Let me test it.
             Sharpe=0.3 on your data (paper claimed 0.8).
             Paper used different data period. Retrieve alternatives."
```

The agent can now:
1. Retrieve strategy papers
2. Extract parameters
3. Test them on YOUR data
4. Use results to iterate ("That didn't work, try another approach")

**Code Pattern:**
```python
class SimpleBacktester:
    def backtest_mean_reversion(self, lag=5, threshold=1.0):
        # Returns BacktestResult with Sharpe, drawdown, etc.
    
    def backtest_momentum(self, lookback=20):
        # Returns BacktestResult

@tool
def backtest_strategy(strategy_name, **params):
    # Agent calls this to validate a proposed strategy
```

**In Production:**
- Connect to your actual backtesting framework (Backtrader, VectorBT, etc.)
- Include transaction costs, slippage, margin
- Add parameter sensitivity analysis
- Compute confidence intervals on Sharpe ratio (use walk-forward validation)

---

### 6. **Core Retrieval Tool with Market Context** ⭐ CRITICAL

**Location in Notebook:** Section 7

**What It Does:**
- Wraps the regime-aware retriever as a LangChain `@tool`
- Agent can call this to retrieve research papers
- Includes deduplication (don't return 3 chunks from same paper)
- Formats results with all metadata

**Why It's Essential:**
Bridges the gap between:
- Agent reasoning ("I need papers on volatility models")
- Retrieval system ("Retrieve + filter by regime + deduplicate + format")

**Code Pattern:**
```python
@tool
def retrieve_financial_research(query: str, k: int = 5, regime_aware: bool = True):
    """Agent calls this to fetch research papers."""
    docs = retriever.retrieve(query, k, regime_aware)
    return [
        {
            "title": doc.metadata["document_title"],
            "type": doc.metadata["document_type"],
            "content": doc.page_content,
            "data_period": doc.metadata["data_period"],
            "key_assumptions": doc.metadata["key_assumptions"],
            "regime_compatibility": doc.metadata["regime_compatibility"],
            # ... more metadata
        }
        for doc in docs
    ]
```

**What to Include:**
- All financial metadata (publication date, data period, assumptions)
- Regime compatibility score (so agent understands applicability)
- Deduplication (group by source_file, return first occurrence)
- Error handling (empty retrieval → inform agent)

---

### 7. **Backtesting Tool for Agent Consumption** ⭐ CRITICAL

**Location in Notebook:** Section 8

**What It Does:**
- Wraps SimpleBacktester as a LangChain `@tool`
- Agent can call this to validate strategies

**Why It's Essential:**
Completes the agentic loop: research → validation → iteration

**Code Pattern:**
```python
@tool
def backtest_strategy(strategy_name: str, lag: int = 5, threshold: float = 1.0):
    """Agent calls this to backtest a proposed strategy."""
    if strategy_name == "mean_reversion":
        result = backtester.backtest_mean_reversion(lag, threshold)
    elif strategy_name == "momentum":
        result = backtester.backtest_momentum(lookback)
    
    return asdict(result)  # {total_return, sharpe_ratio, max_drawdown, ...}
```

---

## Architecture: Tool-Based Agent

**Why This Approach:**

```
User: "Can you implement a mean reversion strategy?"
  ↓
LLM with tools sees [retrieve_financial_research, backtest_strategy]
  ↓
LLM decides: "I'll retrieve papers, then backtest"
  ↓
Agent calls: retrieve_financial_research("mean reversion parameters")
  ↓
Papers returned. Agent extracts: lag=5, threshold=1.0
  ↓
Agent calls: backtest_strategy("mean_reversion", lag=5, threshold=1.0)
  ↓
Results: Sharpe=0.3 (too low!)
  ↓
Agent decides: "Try different parameters or retrieve alternatives"
  ↓
Output: "Mean reversion doesn't work with standard parameters. 
         Here are alternatives from other papers..."
```

This is agentic behavior: the system doesn't just retrieve and answer; it *decides* what to do based on intermediate results.

---

## How to Use This Notebook

### Step 1: Install Dependencies
```bash
pip install langgraph langchain langchain-openai langchain-chroma pandas numpy
```

### Step 2: Set Environment
```bash
# Create .env file
echo "OPENAI_API_KEY=your_key_here" > .env
```

### Step 3: Add Your Documents
```bash
mkdir financial_docs
# Add your PDF research papers here
```

If you don't add PDFs, the code creates synthetic documents for demo.

### Step 4: Run Cells in Order
1. Imports & API setup (Section 1)
2. Market regime tracker (Section 2)
3. Financial document processor (Section 3)
4. Intelligent chunking (Section 4)
5. Vector store setup (Section 5)
6. Regime-aware retriever (Section 5)
7. Backtester (Section 6)
8. Retrieval tool (Section 7)
9. Backtest tool (Section 8)
10. System prompt (Section 9)
11. Agent compilation (Section 10)
12. Test the agent (Section 11)
13. Evaluation (Section 13)

### Step 5: Test Queries
```python
run_agent_query(
    "Can you propose a mean reversion strategy and backtest it?",
    agent_tool_based_compiled,
    thread_id="test_1"
)
```

---

## Key Metrics to Track

### Performance Metrics
- **Latency**: Time from user query to final answer (goal: < 10s)
- **Tool Usage**: Which tools does the agent call for each query?
- **Answer Quality**: Does it cite sources? Mention caveats?

### Financial Metrics (when deployed)
- **Strategy Validation Rate**: % of proposed strategies that pass backtest?
- **Caveats Mentioned**: Does agent include risk warnings?
- **Parameter Accuracy**: Do extracted parameters match paper?

---

## Important Caveats & Limitations

### 1. Synthetic Data
The notebook uses synthetic market data (SimpleBacktester). Replace with real OHLCV:
```python
# Replace this:
self.price_data = ... # synthetic

# With this:
self.price_data = yfinance.download("SPY", "2020-01-01", "2024-01-01")
```

### 2. Simplified Backtester
Doesn't include:
- Transaction costs / slippage
- Position sizing / leverage
- Margin requirements
- Correlated markets (hedging)

### 3. Static Regime Detection
Current regime tracker is simulated. Replace with real feeds:
```python
def _detect_regime(self):
    vix = get_vix_from_api()  # Real
    realized_vol = compute_realized_vol(returns)  # Real
    order_book = get_order_book_depth()  # Real
    # ... use real data
```

### 4. Vector Store Persistence
Currently uses MemorySaver (in-memory). For production:
```python
from langgraph.checkpoint.sql import SQLiteSaver
checkpointer = SQLiteSaver("checkpoints.db")
# Or connect to PostgreSQL for multi-user
```

---

## Next Steps: Immediate Tasks

### Priority 1: Make It Real
- [ ] Replace synthetic PDFs with your research library
- [ ] Connect real market data (historical OHLCV)
- [ ] Integrate your backtesting framework

### Priority 2: Enhance Intelligence
- [ ] Add pipeline agent (more sophisticated multi-step reasoning)
- [ ] Implement parameter sensitivity analysis
- [ ] Add regime-switching strategy proposal (detect current regime, suggest matching strategies)

### Priority 3: Production Ready
- [ ] Replace MemorySaver with persistent DB
- [ ] Add comprehensive logging & monitoring
- [ ] Implement confidence scoring (agent unsure → ask for clarification)
- [ ] Add cost tracking (track cost of retrievals + LLM calls)

### Priority 4: Specialized Quant Features
- [ ] Add correlation analysis tool
- [ ] Add factor analysis tool
- [ ] Add portfolio optimization suggestion
- [ ] Add risk parity backtesting

---

## File Structure
```
/
├── agentic_rag_quant_finance.ipynb  (Main working notebook)
├── IMPLEMENTATION_GUIDE.md           (This file)
├── chroma_db_quant/                  (Vector store - auto created)
├── financial_docs/                   (Add your PDFs here)
└── .env                              (Your API keys)
```

---

## Questions to Consider While Implementing

1. **Data Period Bias**: Your papers are from 2008-2023. How will the agent handle strategies that need recent calibration?

2. **Regime Assumptions**: Does mean reversion work the same in all volatility regimes? Does your backtest test that?

3. **Parameter Sensitivity**: The agent proposes lag=5 for mean reversion. What if the true optimal is lag=7 in this year's data?

4. **Walk-Forward Validation**: Should the agent test strategies in multiple out-of-sample periods?

5. **Risk Management**: Should the agent suggest position sizing based on backtest Sharpe ratio?

---

## References & Resources

- **LangGraph Documentation**: https://langchain-ai.github.io/langgraph/
- **Quantitative Finance**: "Advances in Financial Machine Learning" by Marcos López de Prado
- **Backtesting**: VectorBT docs (https://vectorbt.pro/), Backtrader docs (https://www.backtrader.com/)
- **Regime Detection**: "A Markov Regime-Switching Model of the Equity Risk Premium" (Hamilton & Susmel, 1994)

---

**Happy building! This is a significant project, but the modular design means you can tackle each piece independently.**
