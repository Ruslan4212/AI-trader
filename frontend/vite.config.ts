import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'path'

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './src'),
    },
  },
  server: {
    port: 5174,
    host: true,
    proxy: {
      '/api': {
        target: 'http://ai_quant_backend:8000',
        changeOrigin: true,
      },
      '/ws': {
        target: 'ws://ai_quant_backend:8000',
        ws: true,
      },
    },
  },
})
