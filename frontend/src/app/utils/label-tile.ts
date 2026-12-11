/**
 * How a detector's stored label is drawn: its tile in the Good / Bad pile
 * (`vt-labelset-list`) and, for a label whose item is not in the loaded
 * dataset, its stand-in in the centre panel (`vt-stray-label`, #5769). One
 * spelling for both, so the centre shows exactly the picture the pile does.
 */

/** The icon a stored label shows when its media type draws no thumbnail, or its thumbnail failed to load. */
export function labelFallbackIcon(mediaType: string): string {
  if (mediaType === 'audio') return '♫';
  if (mediaType === 'text') return '¶';
  return '□';
}

/**
 * *url* (a stored label's `/thumbnail` route) with its region box folded in.
 * The route crops to the element's stored box server-side; the box coords are
 * not otherwise part of the URL, so carrying them busts the cached tile when a
 * re-vote changes the box.
 */
export function withRegionParam(url: string, regionBox: readonly number[] | null | undefined): string {
  if (!regionBox || regionBox.length !== 4) return url;
  const sep = url.includes('?') ? '&' : '?';
  return `${url}${sep}region=${regionBox.map((v) => v.toFixed(4)).join(',')}`;
}
