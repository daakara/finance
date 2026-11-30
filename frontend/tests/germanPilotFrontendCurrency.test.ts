import assert from "node:assert";
import { evaluatePreFlightChecks } from "../lib/preflightEvaluator";

console.log("=== Running German Pilot Frontend Currency Resolution Suite ===");

// 1. German Symbol (SAP.DE) with resolved currency EUR should format with €
console.log("1. Verifying German listing with resolved currency EUR formats entry, stop, and targets in €...");
const sapPreflight = evaluatePreFlightChecks({
  symbol: "SAP.DE",
  currency: "EUR",
  currentPrice: 160.0,
  stopLoss: 150.0,
  takeProfit1: 180.0,
  takeProfit2: 200.0,
  optimalEntryMin: 158.0,
  optimalEntryMax: 162.0,
  riskRewardRatio: 2.0,
  isActionable: false,
  canSizeTrade: false,
});

assert.strictEqual(sapPreflight.entryZoneStr.includes("€158.00"), true, "Entry min must be formatted with €");
assert.strictEqual(sapPreflight.entryZoneStr.includes("€162.00"), true, "Entry max must be formatted with €");
assert.strictEqual(sapPreflight.stopLossStr.includes("€150.00"), true, "Stop loss must be formatted with €");
assert.strictEqual(sapPreflight.target1Str.includes("€180.00"), true, "Target 1 must be formatted with €");
assert.strictEqual(sapPreflight.target2Str.includes("€200.00"), true, "Target 2 must be formatted with €");
console.log("   ✓ Confirmed: Resolved EUR displays € symbol across price ladder strings");

// 2. Non-.DE German symbol with resolved currency EUR still formats with € (no .DE-suffix dependence)
console.log("2. Verifying instrument with resolved currency EUR but no .DE suffix formats in €...");
const eurNoSuffix = evaluatePreFlightChecks({
  symbol: "EXSA",
  currency: "EUR",
  currentPrice: 60.0,
  stopLoss: 55.0,
  takeProfit1: 70.0,
  takeProfit2: 80.0,
  optimalEntryMin: 58.0,
  optimalEntryMax: 62.0,
  riskRewardRatio: 2.0,
});
assert.strictEqual(eurNoSuffix.entryZoneStr.includes("€58.00"), true, "Entry min must be formatted with €");
assert.strictEqual(eurNoSuffix.stopLossStr.includes("€55.00"), true, "Stop loss must be formatted with €");
console.log("   ✓ Confirmed: Resolved currency EUR does not depend on .DE symbol suffix");

// 3. US Symbol (AAPL) with resolved currency USD should format with $
console.log("3. Verifying US listing (AAPL) with resolved currency USD formats in $...");
const aaplPreflight = evaluatePreFlightChecks({
  symbol: "AAPL",
  currency: "USD",
  currentPrice: 220.0,
  stopLoss: 210.0,
  takeProfit1: 240.0,
  takeProfit2: 260.0,
  optimalEntryMin: 218.0,
  optimalEntryMax: 222.0,
  riskRewardRatio: 2.0,
  isActionable: true,
  canSizeTrade: true,
});

assert.strictEqual(aaplPreflight.entryZoneStr.includes("$218.00"), true, "Entry min must be formatted with $");
assert.strictEqual(aaplPreflight.entryZoneStr.includes("$222.00"), true, "Entry max must be formatted with $");
assert.strictEqual(aaplPreflight.stopLossStr.includes("$210.00"), true, "Stop loss must be formatted with $");
assert.strictEqual(aaplPreflight.target1Str.includes("$240.00"), true, "Target 1 must be formatted with $");
assert.strictEqual(aaplPreflight.target2Str.includes("$260.00"), true, "Target 2 must be formatted with $");
console.log("   ✓ Confirmed: AAPL with USD displays $ symbol across price ladder strings");

// 4. Missing / Unsupported Currency: Must NOT silently default to USD ($)
console.log("4. Verifying missing/unsupported currency does NOT silently default to $...");
const unknownPreflight = evaluatePreFlightChecks({
  symbol: "UNKNOWN_ASSET",
  currency: undefined,
  currentPrice: 100.0,
  stopLoss: 95.0,
  takeProfit1: 110.0,
  takeProfit2: 120.0,
  optimalEntryMin: 98.0,
  optimalEntryMax: 102.0,
  riskRewardRatio: 2.0,
});

assert.strictEqual(unknownPreflight.entryZoneStr.includes("$"), false, "Entry zone must not silently prepend $");
assert.strictEqual(unknownPreflight.entryZoneStr.includes("€"), false, "Entry zone must not prepend €");
assert.strictEqual(unknownPreflight.entryZoneStr.includes("98.00 – 102.00"), true, "Raw numbers must format without false $ prefix");
assert.strictEqual(unknownPreflight.stopLossStr.includes("$"), false, "Stop loss must not silently prepend $");
assert.strictEqual(unknownPreflight.stopLossStr.includes("95.00"), true, "Stop loss number must format without false $ prefix");
assert.strictEqual(unknownPreflight.target1Str.includes("$"), false, "Target 1 must not silently prepend $");
console.log("   ✓ Confirmed: Missing currency formats numeric values without silent default to $");

console.log("=== ALL GERMAN PILOT FRONTEND CURRENCY TESTS PASSED ===");
