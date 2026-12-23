/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "system-ui", "sans-serif"],
        display: ["'Space Grotesk'", "Inter", "system-ui", "sans-serif"],
        mono: ["'JetBrains Mono'", "ui-monospace", "monospace"],
      },
      colors: {
        // Surfaces (light theme). 950 = page, 900 = card, lower = progressively deeper tints.
        ink: {
          950: "#f3f6ff",
          900: "#ffffff",
          850: "#f8faff",
          800: "#edf1fb",
          700: "#dbe2f3",
          600: "#bcc7e0",
        },
        // Neutral text scale (inverted: low numbers are the strongest text).
        slate: {
          50: "#0b1230", 100: "#111a3f", 200: "#1b2652", 300: "#34416b", 400: "#556084",
          500: "#6f7a9c", 600: "#97a1be", 700: "#c4cce2", 800: "#dde3f2", 900: "#eef1fa",
        },
        line: "#1a2a66", // tint used for hairlines / soft panels: border-line/10
        // Radiant electric blue
        ion: {
          50: "#eaf0ff", 100: "#16308a", 200: "#1b3fc0", 300: "#1f4fe0", 400: "#2f6bff",
          500: "#2457f0", 600: "#1c46cc", 700: "#1a3aa3", 800: "#182f7e", 900: "#14265f",
        },
        // Vivid violet / magenta
        plasma: {
          200: "#6a25d9", 300: "#7c3aed", 400: "#8b5cf6", 500: "#a14bff", 600: "#c026d3",
        },
        coral: { 300: "#e5398a", 400: "#ff4fa3", 500: "#ff2d87" },
        mint: { 300: "#0b9a6a", 400: "#10b981", 500: "#059669" },
        solar: { 300: "#a86400", 400: "#d98200", 500: "#f5a300" },
        flare: { 300: "#d9540a", 400: "#f97316", 500: "#ea580c" },
        alarm: { 300: "#d11a48", 400: "#f03a5f", 500: "#e11d48" },
      },
      keyframes: {
        rise: { "0%": { opacity: "0", transform: "translateY(10px)" }, "100%": { opacity: "1", transform: "none" } },
        spin360: { to: { transform: "rotate(360deg)" } },
        pulseRing: { "0%": { transform: "scale(0.8)", opacity: "0.8" }, "100%": { transform: "scale(2.2)", opacity: "0" } },
        sweep: { "0%": { transform: "translateX(-100%)" }, "100%": { transform: "translateX(100%)" } },
      },
      animation: {
        rise: "rise 0.5s cubic-bezier(.2,.8,.2,1) both",
        "spin-slow": "spin360 6s linear infinite",
        "spin-fast": "spin360 1.2s linear infinite",
        "pulse-ring": "pulseRing 1.8s cubic-bezier(.2,.6,.4,1) infinite",
        sweep: "sweep 1.6s ease-in-out infinite",
      },
    },
  },
  plugins: [],
};
