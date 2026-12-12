/// <reference lib="webworker" />
// Verovio (WASM) engraving in a worker so layout never blocks scrolling or the playback cursor.
import createVerovioModule from 'verovio/wasm';
import { VerovioToolkit } from 'verovio/esm';

type Request =
  | { type: 'load'; id: number; musicxml: string; options: Record<string, unknown> }
  | { type: 'layout'; id: number; options: Record<string, unknown> }
  | { type: 'labels'; id: number; ids: string[] };

let toolkit: VerovioToolkit | null = null;
const ready = createVerovioModule().then((module) => {
  toolkit = new VerovioToolkit(module);
  return toolkit;
});

const BASE_OPTIONS = {
  breaks: 'auto',
  footer: 'none',
  header: 'auto',
  adjustPageHeight: false,
  pageMarginTop: 60,
  pageMarginBottom: 60,
  pageMarginLeft: 60,
  pageMarginRight: 60,
  spacingSystem: 14,
  mnumInterval: 0,
  svgBoundingBoxes: false,
  svgViewBox: false,
  svgRemoveXlink: true,
};

function renderAll(tk: VerovioToolkit): string[] {
  const count = tk.getPageCount();
  const pages: string[] = [];
  for (let page = 1; page <= count; page++) pages.push(tk.renderToSVG(page));
  return pages;
}

self.onmessage = async (event: MessageEvent<Request>) => {
  const message = event.data;
  const tk = await ready;
  try {
    if (message.type === 'load') {
      tk.setOptions({ ...BASE_OPTIONS, ...message.options } as any);
      if (!tk.loadData(message.musicxml)) throw new Error('Verovio could not read the score.');
      const pages = renderAll(tk);
      const timemap = tk.renderToTimemap({ includeMeasures: true, includeRests: true } as any);
      tk.renderToMIDI();
      postMessage({ id: message.id, type: 'loaded', pages, timemap });
    } else if (message.type === 'layout') {
      tk.setOptions({ ...BASE_OPTIONS, ...message.options } as any);
      tk.redoLayout();
      postMessage({ id: message.id, type: 'layout', pages: renderAll(tk) });
    } else if (message.type === 'labels') {
      const labels: Record<string, [string, number, number]> = {};
      for (const id of message.ids) {
        const attr = tk.getElementAttr(id) as Record<string, string>;
        const midi = (tk.getMIDIValuesForElement(id) as any)?.pitch;
        if (attr?.pname && attr.oct !== undefined && typeof midi === 'number') {
          labels[id] = [attr.pname, Number(attr.oct), midi];
        }
      }
      postMessage({ id: message.id, type: 'labels', labels });
    }
  } catch (error) {
    postMessage({ id: message.id, type: 'error', error: String((error as Error).message ?? error) });
  }
};
