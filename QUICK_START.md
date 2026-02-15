# Quick Start: Agentic RAG for Quantitative Finance

## TL;DR: What You Got

A complete agentic RAG system with 7 critical additions:

1. ✅ **Market Regime Tracker** - Understands current VIX/trend/liquidity
2. ✅ **Financial Document Processor** - Classifies papers by type, flags data freshness
3. ✅ **Intelligent Chunking** - Preserves equations, code, parameter tables
4. ✅ **Regime-Aware Retrieval** - Filters documents by current market state
5. ✅ **Backtesting Engine** - Validates strategy claims empirically
6. ✅ **Retrieval Tool** - Agent-friendly wrapper around vector search
7. ✅ **Backtest Tool** - Agent-friendly wrapper around backtester

Result: Agent can iterate ("That strategy didn't work → try alternatives")

---

## Installation (5 minutes)

```bash
# 1. Clone/download the notebook
# agentic_rag_quant_finance.ipynb

# 2. Create environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

**requirements.txt:**
```
langchain==0.1.20
langchain-openai==0.1.0
langgraph==0.0.45
langchain-chroma==0.1.1
pandas==2.0.0
numpy==1.24.0
python-dotenv==1.0.0
```

## Setup (2 minutes)

```bash
# 1. Create .env file
echo "OPENAI_API_KEY=sk-your-key-here" > .env

# 2. Create documents directory
mkdir financial_docs

# 3. Add your PDFs to financial_docs/
cp ~/Downloads/*.pdf financial_docs/
```

## Run (1 minute)

```bash
jupyter notebook
# Open agentic_rag_quant_finance.ipynb
# Run cells in order: 1 → 14
```

## Test It (2 minutes)

```python
# In Section 11 of notebook:
run_agent_query(
    "Can you propose a mean reversion strategy and backtest it?",
    agent_tool_based_compiled,
    thread_id="test_1"
)

# Expected output:
# - Retrieves papers on mean reversion
# - Extracts parameters (lag=5, threshold=1.0)
# - Backtests strategy
# - Reports: "Sharpe=0.35 (paper claimed 0.8. Likely due to [reason])"
# - Suggests alternatives
```

---

## Common Gotchas & Fixes

### Gotcha #1: Empty Retrieval
**Problem:** Agent retrieves 0 documents
```
⚠️ No documents retrieved for query: "mean reversion strategy"
```

**Cause:** No PDFs in `financial_docs/` directory

**Fix:**
```bash
# Notebook creates synthetic documents automatically
# Or add real PDFs to financial_docs/
ls financial_docs/  # Should list your PDFs
```

### Gotcha #2: Slow Retrieval
**Problem:** Takes 10+ seconds to retrieve

**Cause:** Vector store doesn't exist yet (first run embeds all chunks)

**Fix:**
```python
# First run: ~30 seconds (embeds all docs)
# Subsequent runs: ~1-2 seconds (uses cached embeddings)

# If you want to rebuild:
import shutil
shutil.rmtree("./chroma_db_quant")
# Restart notebook from Section 5
```

### Gotcha #3: LLM Calls Expensive
**Problem:** Every agent query costs money

**Cause:** Using gpt-4o-mini (still $15 per 1M input tokens)

**Fix:**
```python
# Use cheaper model for testing:
llm = ChatOpenAI(
    model="gpt-3.5-turbo",  # ~$0.50 per 1M input tokens
    temperature=0.3,
    api_key=openai_api_key
)

# For production: cache results
# from langchain.cache import RedisCache
```

### Gotcha #4: Synthetic Data Not Real
**Problem:** Backtest Sharpe=0.8 but live trading fails

**Cause:** Using random synthetic price data, not real market data

**Fix:**
```python
# In SimpleBacktester.__init__:

# Replace this:
returns = np.random.normal(0.0005, 0.015, len(dates))

# With this:
import yfinance
spy = yfinance.download("SPY", "2020-01-01", "2024-01-01")
returns = spy["Adj Close"].pct_change()
```

### Gotcha #5: Agent Doesn't Call Both Tools
**Problem:** Agent retrieves papers but doesn't backtest

**Cause:** System prompt not clear about when to use both

**Fix:** Refine system prompt
```python
SYSTEM_PROMPT_QUANT = SystemMessage(content="""
...
BACKTEST RULE:
When user asks "Can I do [strategy]?" or "Does [strategy] work?":
1. Retrieve papers on that strategy
2. Extract parameters from papers
3. ALWAYS backtest those parameters
4. Only then answer with results
...
""")
```

### Gotcha #6: Regime Filter Too Aggressive
**Problem:** Retrieves 0 documents because regime score = 0

**Cause:** `RegimeAwareRetriever` penalties are too high

**Fix:**
```python
# In RegimeAwareRetriever._compute_regime_compatibility_score:

# More lenient scoring:
if freshness == "stale":
    score *= 0.8  # Was 0.6 (too aggressive)
if regime.volatility_level in ["high", "extreme"]:
    score *= 1.05  # Slight boost, not 1.1
```

---

## Key Customizations (Most Common)

### Customization #1: Change Backtesting Strategy

```python
# Current: Mean reversion & momentum only
# Add your own strategy:

class SimpleBacktester:
    def backtest_my_strategy(self, param1, param2):
        """Your custom strategy logic."""
        signals = ... # Your strategy
        returns = ... # Compute strategy returns
        
        return BacktestResult(
            strategy_name="My Strategy",
            total_return=...,
            sharpe_ratio=...,
            max_drawdown=...,
            win_rate=...,
            num_trades=...,
            notes="..."
        )

# Add tool:
@tool
def backtest_strategy(...):
    ...
    elif strategy_name == "my_strategy":
        result = backtester.backtest_my_strategy(param1, param2)
    ...
```

### Customization #2: Change Document Types

```python
# Current: "academic_paper", "whitepaper", "technical_doc", "research_note"
# Add domain-specific types:

def classify_document_type(filename, first_page_text):
    ...
    if "factor model" in text_lower:
        return "factor_research"
    elif "ml model" in text_lower:
        return "ml_trading"
    elif "risk" in filename_lower:
        return "risk_management"
    ...
```

### Customization #3: Add More Metadata

```python
# Current metadata: title, type, data_period, assumptions, etc.
# Add custom fields:

base_metadata = {
    ...
    "asset_class": self._detect_asset_class(first_page),
    "model_type": self._detect_model_type(first_page),
    "has_code": "code" in first_page.lower(),
    "has_backtests": "backtest" in first_page.lower(),
    "citation_count": estimate_from_text(first_page),  # Rough estimate
}
```

### Customization #4: Better Regime Detection

```python
class MarketRegimeTracker:
    def __init__(self, data_source="yahoo"):  # "yahoo", "binance", "your_api"
        self.data_source = data_source
    
    def _detect_regime(self):
        if self.data_source == "yahoo":
            import yfinance
            spy = yfinance.Ticker("SPY")
            info = spy.info
            vix = info.get("impliedVolatility", 0.2)
        elif self.data_source == "your_api":
            vix = self.your_api.get_vix()
        
        # Use REAL vix, not simulated
        if vix < 0.15:
            vol_level = "low"
        elif vix < 0.25:
            vol_level = "normal"
        ...
```

---

## Testing Checklist

- [ ] Notebook runs without errors (Section 1-5)
- [ ] Documents loaded: `len(documents) > 0` ✓
- [ ] Vector store created: `chroma_db_quant/` exists ✓
- [ ] Retrieval works: `test_results = retrieve_financial_research.invoke({"query": "test"})` ✓
- [ ] Backtest works: `result = backtest_strategy.invoke({"strategy_name": "mean_reversion"})` ✓
- [ ] Agent runs: `run_agent_query("test query", agent_tool_based_compiled)` ✓
- [ ] Agent retrieves: Check logs for "Tool called: retrieve_financial_research" ✓
- [ ] Agent backtests: Check logs for "Tool called: backtest_strategy" ✓

---

## Performance Targets

| Metric | Target | Your System |
|--------|--------|---|
| Document load time | < 1 sec | ___ |
| Vector embed time | < 10 sec | ___ |
| Single retrieval | < 2 sec | ___ |
| Single backtest | < 1 sec | ___ |
| Full agent query | < 10 sec | ___ |
| Memory usage | < 1 GB | ___ |

---

## Debugging: Trace an Agent Query

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# Now run a query and watch logs:
result = agent_tool_based_compiled.invoke(
    {"messages": [HumanMessage(content="Test query")]},
    config={"configurable": {"thread_id": "debug_1"}}
)

# Logs will show:
# [INFO] Processing: Test query...
# [INFO] Tool called: retrieve_financial_research
# [INFO] Retrieved 3 documents...
# [INFO] Tool called: backtest_strategy
# [INFO] Backtest completed...
# [INFO] No tool call – answering directly
```

---

## Next: Advanced Features

### Feature #1: Multi-Strategy Backtest
```python
def backtest_multiple_strategies(strategies: List[Dict]):
    """Backtest 10 variations of mean reversion."""
    results = []
    for lag in [3, 5, 7, 10]:
        for threshold in [0.5, 1.0, 1.5]:
            result = backtester.backtest_mean_reversion(lag, threshold)
            results.append(result)
    
    df = pd.DataFrame([asdict(r) for r in results])
    return df.sort_values("sharpe_ratio", ascending=False)
```

### Feature #2: Walk-Forward Validation
```python
def walk_forward_test(strategy, window=252, step=63):
    """Test strategy on rolling windows (avoid lookahead bias)."""
    results = []
    
    for train_end in range(window, len(prices), step):
        test_start = train_end
        test_end = test_start + step
        
        # Train on [0:train_end]
        # Test on [test_start:test_end]
        result = backtest_on_window(strategy, test_start, test_end)
        results.append(result)
    
    return results  # [R1, R2, R3, ...] for each window
```

### Feature #3: Parameter Sensitivity Analysis
```python
def analyze_parameter_sensitivity(strategy, param_ranges):
    """Test which parameters are most important."""
    results = []
    
    for param_combo in itertools.product(*param_ranges):
        result = backtest_strategy(strategy, *param_combo)
        results.append({
            "params": param_combo,
            "sharpe": result.sharpe_ratio,
            "drawdown": result.max_drawdown
        })
    
    return pd.DataFrame(results)
    # Shows: Which param changes hurt/help most?
```

---

## Files Provided

1. **agentic_rag_quant_finance.ipynb** - Complete working notebook
2. **IMPLEMENTATION_GUIDE.md** - Deep dive on each component
3. **TAX_vs_QUANT_COMPARISON.md** - Why quant is different
4. **QUICK_START.md** - This file

---

## Support & Debugging

**Issue: "ModuleNotFoundError: No module named 'langgraph'"**
```bash
pip install --upgrade langgraph langchain langchain-openai
```

**Issue: "OpenAI API key not found"**
```bash
cat .env  # Verify file exists and has your key
echo "OPENAI_API_KEY=sk-..." > .env  # Recreate if missing
```

**Issue: "Chroma collection is empty"**
```bash
rm -rf chroma_db_quant/  # Delete cache
# Re-run Section 5 (will rebuild vector store)
```

**Issue: "Agent always returns same answer, never uses tools"**
```python
# Check if LLM properly bound to tools:
print(llm_with_tools)  # Should show tool bindings
print(tools)  # Should show [retrieve_financial_research, backtest_strategy]

# Verify system prompt is set:
print(SYSTEM_PROMPT_QUANT)
```

---

## Timeline to Production

- **Week 1:** Install, test, add your documents
- **Week 2:** Customize for your use case, add real market data
- **Week 3:** Add parameter sensitivity analysis, walk-forward validation
- **Week 4:** Deploy to API/web app, monitor performance

Estimated effort: **40-60 hours** to production-ready system

---

Good luck! This is a solid foundation. Each piece is independently useful, but together they create true agentic behavior: **research → validate → iterate → decide**.
