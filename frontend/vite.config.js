import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
export default defineConfig({
    plugins: [react()],
    server: {
        proxy: {
            '/analyze': 'http://localhost:8000',
            '/chat': 'http://localhost:8000',
            '/health': 'http://localhost:8000',
            '/login': 'http://localhost:8000',
            '/register': 'http://localhost:8000',
            '/history': 'http://localhost:8000',
            '/report': 'http://localhost:8000',
        }
    }
});
