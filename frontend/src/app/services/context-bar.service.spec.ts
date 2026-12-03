import { DestroyRef } from '@angular/core';
import { TestBed } from '@angular/core/testing';

import { ContextBarService, type ContextBarPins } from './context-bar.service';

/** A `DestroyRef` a spec tears down by hand, standing in for a view's. */
function viewLifetime(): { ref: DestroyRef; destroy: () => void } {
  const callbacks: (() => void)[] = [];
  const ref = {
    onDestroy: (callback: () => void) => {
      callbacks.push(callback);
      return () => {};
    },
  } as unknown as DestroyRef;
  return { ref, destroy: () => callbacks.forEach((callback) => callback()) };
}

describe('ContextBarService (#5734)', () => {
  let service: ContextBarService;
  const browse: ContextBarPins = { detector: { kind: 'none', why: 'Browse uses no detector' } };
  const people: ContextBarPins = { detector: { kind: 'none', why: 'People uses no detector' } };

  beforeEach(() => {
    service = TestBed.inject(ContextBarService);
  });

  it('pins nothing until a view asks', () => {
    expect(service.pins()).toEqual({});
  });

  it("holds a view's pins until the view goes", () => {
    const view = viewLifetime();
    service.pin(browse, view.ref);
    expect(service.pins()).toBe(browse);

    view.destroy();
    expect(service.pins()).toEqual({});
  });

  it('lets a view refine its pins, and clears the last of them when it goes', () => {
    const view = viewLifetime();
    const refined: ContextBarPins = { detector: { kind: 'label', label: 'Owl', why: 'Find results of Owl' } };
    service.pin(browse, view.ref);
    service.pin(refined, view.ref);
    expect(service.pins()).toBe(refined);

    view.destroy();
    expect(service.pins()).toEqual({});
  });

  it("leaves the next view's pins alone when the last view goes after it pinned", () => {
    const leaving = viewLifetime();
    const arriving = viewLifetime();
    service.pin(browse, leaving.ref);
    service.pin(people, arriving.ref);

    leaving.destroy();
    expect(service.pins()).toBe(people);
  });
});
