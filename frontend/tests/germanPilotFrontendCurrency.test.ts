import assert from "node:assert";
import { evaluatePreFlightChecks } from "../lib/preflightEvaluator";

console.log("=== Running German Pilot Frontend EUR Currency Label Suite ===");

// 1. German Symbol (SAP.DE) should format with €
console.log("1. Verifying German listing (SAP.DE) formats entry, stop, and targets in €...");
const sapPreflight = evaluatePreFlightChecks({
  symbol: "SAP.DE",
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
console.log("   ✓ Confirmed: SAP.DE displays € symbol across price ladder strings");

// 2. US Symbol (AAPL) should format with $
console.log("2. Verifying US listing (AAPL) formats in $...");
const aaplPreflight = evaluatePreFlightChecks({
  symbol: "AAPL",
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
console.log("   ✓ Confirmed: AAPL displays $ symbol across price ladder strings");

console.log("=== ALL GERMAN PILOT FRONTEND CURRENCY TESTS PASSED ===");
