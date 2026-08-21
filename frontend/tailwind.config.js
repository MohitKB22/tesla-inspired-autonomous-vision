/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        // Dark automotive palette. Deliberately low-chroma so the only
        // saturated colour on screen is meaningful state (risk, light state).
        ink: {
          900: '#07090c',
          850: '#0b0e13',
          800: '#0f131a',
          750: '#141922',
          700: '#1a202b',
          600: '#232b38',
          500: '#2f3947',
        },
        edge: '#26303d',
        muted: '#7b8798',
        bright: '#e8edf4',
        risk: {
          low: '#3ddc97',
          medium: '#f5a524',
          high: '#ff4d5e',
          unknown: '#7b8798',
        },
        accent: '#4da3ff',
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'Segoe UI', 'sans-serif'],
        mono: ['JetBrains Mono', 'SFMono-Regular', 'Menlo', 'monospace'],
      },
      fontSize: {
        '2xs': ['0.6875rem', { lineHeight: '1rem' }],
      },
      boxShadow: {
        panel: '0 1px 0 0 rgba(255,255,255,0.03) inset, 0 8px 24px -12px rgba(0,0,0,0.8)',
      },
      animation: {
        'pulse-slow': 'pulse 2.4s cubic-bezier(0.4, 0, 0.6, 1) infinite',
      },
    },
  },
  plugins: [],
};
