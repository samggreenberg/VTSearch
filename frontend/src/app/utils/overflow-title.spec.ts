import { installOverflowTitles, syncOverflowTitle } from './overflow-title';

/** Give *el* a layout jsdom does not compute: how wide its text is, and how wide its box. */
function setWidths(el: HTMLElement, scrollWidth: number, clientWidth: number): void {
  Object.defineProperty(el, 'scrollWidth', { configurable: true, value: scrollWidth });
  Object.defineProperty(el, 'clientWidth', { configurable: true, value: clientWidth });
}

/** An ellipsized block holding *html*, attached to the document. */
function ellipsized(html: string): HTMLElement {
  const el = document.createElement('div');
  el.style.overflow = 'hidden';
  el.style.whiteSpace = 'nowrap';
  el.style.textOverflow = 'ellipsis';
  el.innerHTML = html;
  document.body.appendChild(el);
  return el;
}

/**
 * Text cut off with an ellipsis shows the rest of itself on hover, and text
 * that fits shows nothing (#5725).
 */
describe('syncOverflowTitle', () => {
  afterEach(() => {
    document.body.innerHTML = '';
  });

  it('gives truncated text its full text as a title', () => {
    const el = ellipsized('1,234/5,678   media');
    setWidths(el, 200, 100);
    syncOverflowTitle(el);
    expect(el.getAttribute('title')).toBe('1,234/5,678 media');
  });

  it('gives text that fits no title', () => {
    const el = ellipsized('Loading dataset');
    setWidths(el, 100, 100);
    syncOverflowTitle(el);
    expect(el.hasAttribute('title')).toBe(false);
  });

  it("leaves the template's own title alone", () => {
    const el = ellipsized('Loading dataset');
    el.setAttribute('title', 'Loading dataset · Step 3 of 4');
    setWidths(el, 200, 100);
    syncOverflowTitle(el);
    expect(el.getAttribute('title')).toBe('Loading dataset · Step 3 of 4');
  });

  it('fills an empty title, which only stops one being inherited', () => {
    const el = ellipsized('cats/a-very-long-file-name.png');
    el.setAttribute('title', '');
    setWidths(el, 200, 100);
    syncOverflowTitle(el);
    expect(el.getAttribute('title')).toBe('cats/a-very-long-file-name.png');
  });

  it('titles the ellipsized block when the pointer is on an inline element inside it', () => {
    const el = ellipsized('Dataset <b>with a long name</b>');
    setWidths(el, 200, 100);
    syncOverflowTitle(el.querySelector('b')!);
    expect(el.getAttribute('title')).toBe('Dataset with a long name');
  });

  it('stops at the first block, since an ellipsis only cuts the text of its own block', () => {
    const el = ellipsized('<div>a block of its own</div>');
    setWidths(el, 200, 100);
    const inner = el.querySelector('div')!;
    syncOverflowTitle(inner);
    expect(el.hasAttribute('title')).toBe(false);
    expect(inner.hasAttribute('title')).toBe(false);
  });

  it('ignores text in a block that does not ellipsize', () => {
    const el = document.createElement('div');
    el.textContent = 'wraps instead';
    document.body.appendChild(el);
    setWidths(el, 200, 100);
    syncOverflowTitle(el);
    expect(el.hasAttribute('title')).toBe(false);
  });

  it('gives a line-clamped block its full text when it has more lines than it shows', () => {
    const el = document.createElement('div');
    el.style.setProperty('-webkit-line-clamp', '2');
    el.textContent = 'A description long enough to need more than two lines';
    document.body.appendChild(el);
    Object.defineProperty(el, 'scrollHeight', { configurable: true, value: 60 });
    Object.defineProperty(el, 'clientHeight', { configurable: true, value: 30 });
    syncOverflowTitle(el);
    expect(el.getAttribute('title')).toBe('A description long enough to need more than two lines');
  });

  it('follows the text as it changes', () => {
    const el = ellipsized('12/345 media');
    setWidths(el, 200, 100);
    syncOverflowTitle(el);
    el.textContent = '13/345 media';
    syncOverflowTitle(el);
    expect(el.getAttribute('title')).toBe('13/345 media');
  });

  it('takes its title back once the text fits, restoring what it replaced', () => {
    const plain = ellipsized('Some long label');
    setWidths(plain, 200, 100);
    syncOverflowTitle(plain);
    setWidths(plain, 100, 100);
    syncOverflowTitle(plain);
    expect(plain.hasAttribute('title')).toBe(false);

    const blocked = ellipsized('Another long label');
    blocked.setAttribute('title', '');
    setWidths(blocked, 200, 100);
    syncOverflowTitle(blocked);
    setWidths(blocked, 100, 100);
    syncOverflowTitle(blocked);
    expect(blocked.getAttribute('title')).toBe('');
  });

  it('never takes back a title the template set after this one', () => {
    const el = ellipsized('Some long label');
    setWidths(el, 200, 100);
    syncOverflowTitle(el);
    el.setAttribute('title', 'Set by a binding');
    setWidths(el, 100, 100);
    syncOverflowTitle(el);
    expect(el.getAttribute('title')).toBe('Set by a binding');
  });
});

describe('installOverflowTitles', () => {
  afterEach(() => {
    document.body.innerHTML = '';
  });

  it('titles truncated text on hover, until it is stopped', () => {
    const stop = installOverflowTitles(document);
    const first = ellipsized('A long dataset name');
    setWidths(first, 200, 100);
    // A component that stops the event still gets its tooltip: the listener captures.
    first.addEventListener('mouseover', (e) => e.stopPropagation());
    first.dispatchEvent(new MouseEvent('mouseover', { bubbles: true }));
    expect(first.getAttribute('title')).toBe('A long dataset name');

    stop();
    const second = ellipsized('Another long dataset name');
    setWidths(second, 200, 100);
    second.dispatchEvent(new MouseEvent('mouseover', { bubbles: true }));
    expect(second.hasAttribute('title')).toBe(false);
  });
});
