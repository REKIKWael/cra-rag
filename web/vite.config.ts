import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  devtools: {
    apply: 'serve',
  },
  plugins: [react()],
  server: {
    proxy: {
      // /api/health dans React devient http://localhost:8000/health
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
	  // /backoffice/api/exchanges/ devient http://localhost:8001/api/exchanges/
      '/backoffice': {
        target: 'http://localhost:8001',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/backoffice/, ''),
      },
    },
  },
})