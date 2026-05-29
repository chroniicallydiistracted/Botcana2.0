import { describe, expect, it } from "bun:test";

import { resolveEvalDiagnosticsConfig, type DiagnosticRates } from "./ml-evaluate.js";

const baseline: DiagnosticRates = {
  completionRate: 1,
  deadlockRate: 0,
  fallbackPassTurnPerGame: 15,
  fallbackConcedePerGame: 0,
  validationRejectsPerGame: 28,
  unsupportedSkipsPerGame: 0,
};

describe("resolveEvalDiagnosticsConfig — promotion requires diagnostic enforcement", () => {
  it("smoke runs (no promotion) default to diagnostics off", () => {
    const config = resolveEvalDiagnosticsConfig({ promotion: false, strictDiagnostics: false });
    expect(config.mode).toBe("off");
  });

  it("THROWS when promotion mode is set without a baseline or strict diagnostics", () => {
    expect(() =>
      resolveEvalDiagnosticsConfig({ promotion: true, strictDiagnostics: false }),
    ).toThrow(/PROMOTION=1 requires diagnostic enforcement/);
  });

  it("promotion + strict diagnostics → absolute mode", () => {
    const config = resolveEvalDiagnosticsConfig({ promotion: true, strictDiagnostics: true });
    expect(config.mode).toBe("absolute");
  });

  it("promotion + baseline → baseline mode (preferred)", () => {
    const config = resolveEvalDiagnosticsConfig({ promotion: true, strictDiagnostics: false, baseline });
    expect(config.mode).toBe("baseline");
    expect(config.baseline).toEqual(baseline);
  });

  it("a baseline always wins (even outside promotion)", () => {
    const config = resolveEvalDiagnosticsConfig({ promotion: false, strictDiagnostics: false, baseline });
    expect(config.mode).toBe("baseline");
  });
});
