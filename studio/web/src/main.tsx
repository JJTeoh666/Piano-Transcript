import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { App } from './App';
import { init, useStore } from './lib/store';
import { player } from './audio/player';
import './styles.css';

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
void init();
// Handles for automated checks and debugging from the WebView dev tools.
(window as any).__studio = { player, useStore };
