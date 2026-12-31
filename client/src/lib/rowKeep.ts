// rowKeep: a row whose facts have not changed is handed back to React as the very same element, and
// React then skips it without looking inside.
//
// The map page renders often (a camera step, a feed's answer), and the Layers list lists every layer of
// an open group, about 140 rows with every group open. A row that is off depends on a handful of values;
// comparing those is all its next render costs.
export class RowKeep<E> {
  private readonly kept = new Map<string, { facts: readonly unknown[]; row: E }>();
  /** the kept row while `facts` are the same values, else a new one from `make` */
  row(id: string, facts: readonly unknown[], make: () => E): E {
    const was = this.kept.get(id);
    if (was && was.facts.length === facts.length && was.facts.every((f, i) => Object.is(f, facts[i]))) return was.row;
    const row = make();
    this.kept.set(id, { facts, row });
    return row;
  }
}
