import { describe, expect, it } from "vitest";
import { divergingColor, fmtInt, fmtNum, fmtPct } from "./format";

describe("format helpers", () => {
  it("handles missing and non-finite values", () => {
    expect(fmtNum(null)).toBe("–");
    expect(fmtInt(Number.POSITIVE_INFINITY)).toBe("–");
    expect(fmtPct(undefined)).toBe("–");
  });

  it("formats percentages", () => {
    expect(fmtPct(0.1234)).toBe("12.3%");
  });

  it("diverging scale is neutral at zero and saturated at the ends", () => {
    expect(divergingColor(0)).toBe("rgb(243, 246, 255)");
    expect(divergingColor(1)).toBe("rgb(240, 58, 95)");
    expect(divergingColor(-5)).toBe("rgb(47, 107, 255)");
  });
});
