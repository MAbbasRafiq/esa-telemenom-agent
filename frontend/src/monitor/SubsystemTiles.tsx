/**
 * One tile per subsystem: green / amber / red with the last-24-hour count.
 * Clicking a tile shows that subsystem's channels in the plot.
 */
import { TILE_STYLE, subsystemLabel } from "./format";
import type { SubsystemTile } from "./types";

export default function SubsystemTiles({
  tiles,
  selected,
  onSelect,
}: {
  tiles: SubsystemTile[];
  selected: string | null;
  onSelect: (subsystem: string) => void;
}) {
  if (tiles.length === 0) {
    return (
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="h-[76px] animate-pulse rounded-xl border border-[var(--color-line)] bg-white/60" />
        ))}
      </div>
    );
  }
  return (
    <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
      {tiles.map((tile) => {
        const look = TILE_STYLE[tile.state];
        const active = tile.subsystem === selected;
        return (
          <button
            key={tile.subsystem}
            type="button"
            onClick={() => onSelect(tile.subsystem)}
            className={[
              "rounded-xl border bg-white px-4 py-3 text-left shadow-sm transition hover:shadow",
              look.ring,
              active ? "ring-2 ring-[var(--color-accent)] ring-offset-1" : "",
            ].join(" ")}
            aria-pressed={active}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-sm font-semibold text-[var(--color-ink)]">{subsystemLabel(tile.subsystem)}</span>
              <span className="flex items-center gap-1.5 text-xs font-medium text-[var(--color-ink-muted)]">
                <span className={`h-2.5 w-2.5 rounded-full ${look.dot} ${tile.state === "red" ? "animate-pulse" : ""}`} />
                {look.word}
              </span>
            </div>
            <p className="mt-1.5 text-xs text-[var(--color-ink-muted)]">
              {tile.n_channels} channels · {tile.events_24h} event{tile.events_24h === 1 ? "" : "s"} in 24 h
            </p>
          </button>
        );
      })}
    </div>
  );
}
