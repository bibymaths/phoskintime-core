// A bundle's drawing: rebuilt from plain shapes and text only (no script, style, link, image or event handler), so
// a bundle from anywhere cannot run code in the page. Parts with data-k select panels.
import { svg } from './plot.js';

const ELEMENTS = new Set(['svg', 'g', 'rect', 'circle', 'ellipse', 'line', 'polyline', 'polygon', 'path', 'text', 'tspan', 'title']);
const ATTRIBUTES = new Set(['data-k', 'class', 'x', 'y', 'x1', 'y1', 'x2', 'y2', 'cx', 'cy', 'r', 'rx', 'ry', 'd',
  'points', 'width', 'height', 'viewBox', 'transform', 'text-anchor', 'fill', 'stroke', 'stroke-width', 'font-size']);

function copy(node) {
  if (node.nodeType === Node.TEXT_NODE) return document.createTextNode(node.textContent);
  if (node.nodeType !== Node.ELEMENT_NODE || !ELEMENTS.has(node.localName)) return null;
  const attrs = {};
  for (const a of node.attributes) if (ATTRIBUTES.has(a.name) && !/url\s*\(/i.test(a.value)) attrs[a.name] = a.value;
  return svg(node.localName, attrs, ...Array.from(node.childNodes, copy).filter(Boolean));
}

/** @returns the figure element; `pick(panel ids)` on a click on a part that has panels */
export function figureElement(figure, pick) {
  const parsed = new DOMParser().parseFromString(figure.svg, 'image/svg+xml').documentElement;
  const drawing = parsed.localName === 'svg' ? copy(parsed) : null;
  const box = document.createElement('figure');
  box.className = 'pkt-figure';
  if (!drawing) return box;
  drawing.addEventListener('click', (ev) => {
    const keys = [];
    for (let n = ev.target; n && n !== box; n = n.parentNode) {
      const k = n.getAttribute?.('data-k');
      if (k) keys.unshift(k);
    }
    const key = keys.join('/');
    const ids = figure.panels?.[key];
    if (!ids?.length) return;
    for (const e of drawing.querySelectorAll('[aria-current]')) e.removeAttribute('aria-current');
    ev.target.closest('[data-k]')?.setAttribute('aria-current', 'true');
    pick(ids);
  });
  const caption = document.createElement('figcaption');
  caption.textContent = figure.title ?? '';
  box.append(drawing, caption);
  return box;
}
