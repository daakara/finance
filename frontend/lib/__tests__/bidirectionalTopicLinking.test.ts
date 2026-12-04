import { describe, it, expect } from "vitest";
import {
  getStrategiesForTicker,
  getCommitteeSlugForMembership,
} from "../seoCatalogs";

describe("Bidirectional topic linking catalog helpers", () => {
  it("resolves only strategies that reference the given ticker", () => {
    expect(getStrategiesForTicker("NVDA").map((s) => s.slug)).toEqual([
      "minervini-vcp",
    ]);
    expect(getStrategiesForTicker("cprx").map((s) => s.slug)).toEqual([
      "magic-formula",
    ]);
    expect(getStrategiesForTicker("AAPL")).toEqual([]);
  });

  it("maps documented committee memberships to canonical slugs and returns null when unpublished", () => {
    expect(getCommitteeSlugForMembership("Energy & Commerce")).toBe(
      "energy-commerce"
    );
    expect(
      getCommitteeSlugForMembership("Senate Armed Services Committee")
    ).toBe("armed-services");
    expect(
      getCommitteeSlugForMembership("Foreign Affairs Committee (Chairman)")
    ).toBe("foreign-affairs");
    expect(
      getCommitteeSlugForMembership("Permanent Select Committee on Intelligence")
    ).toBe("intelligence");
    expect(
      getCommitteeSlugForMembership("Financial Services (Capital Markets)")
    ).toBe("financial-services");

    // Unpublished memberships must return null so they render as plain text
    expect(
      getCommitteeSlugForMembership("Agriculture, Nutrition & Forestry")
    ).toBeNull();
    expect(getCommitteeSlugForMembership("Former Speaker of the House")).toBeNull();
    expect(getCommitteeSlugForMembership("Finance")).toBeNull();
  });
});
