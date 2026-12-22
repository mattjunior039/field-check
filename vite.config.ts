import { defineConfig } from 'vitest/config'
export default defineConfig({
  base: './',
  worker: { format: 'es' },
  build: { target: 'es2022' },
  test: { testTimeout: 120_000 },   // the audit tests train real classifiers
  server: { watch: { ignored: ['**/data/**', '**/sets/**', '**/.venv/**'] } },
})
