// Both studies average game grades with the same four starting entries.
function averageGrades(field, through, season) {
  const teams = [...field.values()];
  // Each row gives opponents a total weight of n/(4+n), strictly below 1.
  for (let pass = 0; pass < 200; pass++) {
    let change = 0;
    for (const t of teams) {
      const total = t.log.reduce((sum, g) => sum + g.opponent.rating + g.margin, 3 * t.prior);
      const rating = total / (4 + t.log.length);
      change = Math.max(change, Math.abs(rating - t.rating));
      t.rating = rating;
    }
    if (change < 1e-12) {
      return teams.filter(t => t.log.length || through < season.weeks.length)
        .sort((a, b) => b.rating - a.rating || (a.name < b.name ? -1 : 1));
    }
  }
  throw new Error("Team ratings did not converge");
}
