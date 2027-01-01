(() => {
  "use strict";

  // Each map holds the probability of each seed surviving that subtree.
  // Sampling uses the same fixed bracket, passing only the drawn winners on.
  function tournament(field, odds, draw = false) {
    const rounds = [[], [], [], []];
    function game(left, right, round) {
      const winners = new Map();
      const add = (seed, p) => winners.set(seed, (winners.get(seed) || 0) + p);
      for (const [a, pa] of left) {
        for (const [b, pb] of right) {
          const p = odds(field[a - 1], field[b - 1]);
          if (draw) {
            const win = Math.random() < p;
            rounds[round].push([win ? a : b, win ? b : a, win ? p : 1 - p]);
            add(win ? a : b, 1);
          } else {
            add(a, pa * pb * p);
            add(b, pa * pb * (1 - p));
          }
        }
      }
      return winners;
    }
    const seed = n => new Map([[n, 1]]);
    const quarters = [1, 4, 2, 3].map(n =>
      game(seed(n), game(seed(9 - n), seed(8 + n), 0), 1));
    const semis = [game(quarters[0], quarters[1], 2), game(quarters[2], quarters[3], 2)];
    const champion = game(semis[0], semis[1], 3);
    return {rounds, probabilities: [
      new Map(quarters.flatMap(q => [...q])),
      new Map(semis.flatMap(q => [...q])),
      champion
    ]};
  }

  function percent(p) {
    if (p > 0 && p < .0005) return "<0.1%";
    if (p < 1 && p >= .9995) return ">99.9%";
    return (100 * p).toFixed(1) + "%";
  }

  window.v5Bracket = (teams, odds) => {
    const root = document.getElementById("bracket");
    if (!root) return;
    if (teams.length < 12) { root.replaceChildren(); return; }
    const open = root.querySelector("details")?.open;
    root.innerHTML = `
      <details>
        <summary>Run a 12-team playoff</summary>
        <p>Start with the V5 top 12 or change any seed. Picking a team already in the field swaps the two seeds. The top four get byes.</p>
        <p class="caption">This hypothetical playoff uses neutral fields and fixed seeds. No postseason games feed the model. Each percentage sums every possible path to that round or the title.</p>
        <table aria-label="Playoff advancement probabilities">
          <thead><tr>
            <th scope="col" aria-label="Seed">#</th>
            <th scope="col">Team</th>
            <th scope="col" aria-label="Reach semifinals">Semis</th>
            <th scope="col" aria-label="Reach final">Final</th>
            <th scope="col" aria-label="Win title">Title</th>
          </tr></thead>
          <tbody></tbody>
        </table>
        <p class="br-lead" role="status"></p>
        <p class="caption">Seed 1 plays the 8/9 winner, 4 plays 5/12, 2 plays 7/10 and 3 plays 6/11. The first two paths meet in one semifinal, the last two in the other.</p>
        <div class="br-actions">
          <button type="button" class="br-draw">Simulate once</button>
          <button type="button" class="br-reset">Reset to top 12</button>
        </div>
        <div class="br-result"></div>
      </details>`;
    const get = s => root.querySelector(s);
    const details = get("details");
    const field = Array.from({length: 12}, (_, i) => i);
    const rows = [];
    const draw = get(".br-draw");
    const results = get(".br-result");
    const team = seed => teams[field[seed - 1]];
    const describe = seed => "#" + seed + " " + team(seed).team;

    function update() {
      const {probabilities} = tournament(field, odds);
      const title = probabilities[2];
      const best = Math.max(...title.values());
      const leaders = [];
      rows.forEach(({select, label, img, cells}, i) => {
        const entry = teams[field[i]];
        select.value = field[i];
        label.textContent = entry.team;
        img.style.visibility = "visible";
        img.src = "https://a.espncdn.com/combiner/i?img=/i/teamlogos/ncaa/500/" +
          encodeURIComponent(entry.id) + ".png&w=112&h=112";
        const seed = i + 1;
        cells.forEach((cell, j) => {
          const p = probabilities[j].get(seed);
          cell.textContent = percent(p);
          if (j === 2) cell.style.setProperty("--share", (100 * p) + "%");
        });
        if (best - title.get(seed) < 1e-10) leaders.push(entry.team);
      });
      const favorite = leaders.length === 1 ? leaders[0] + " has" :
        leaders.length === 2 ? leaders.join(" and ") + " share" : leaders.length + " teams share";
      get(".br-lead").textContent = favorite + " the best title chance at " + percent(best) + ".";
      draw.textContent = "Simulate once";
      results.replaceChildren();
    }

    function init() {
      if (!details.open || rows.length) return;
      const options = teams.map((t, i) => new Option(t.team, i))
        .sort((a, b) => a.text.localeCompare(b.text));
      const body = get("tbody");
      field.forEach((_, i) => {
        const row = body.insertRow();
        row.insertCell().textContent = i + 1;
        const th = document.createElement("th");
        th.scope = "row";
        th.innerHTML = `<label><img width="22" height="22" alt=""><span aria-hidden="true"></span>
          <select aria-label="Team at seed ${i + 1}"></select></label>`;
        row.append(th);
        const select = th.querySelector("select");
        const img = th.querySelector("img");
        img.onerror = () => { img.style.visibility = "hidden"; };
        select.replaceChildren(...options.map(o => o.cloneNode(true)));
        select.onchange = () => {
          const chosen = +select.value;
          const other = field.indexOf(chosen);
          if (other !== -1) field[other] = field[i];
          field[i] = chosen;
          update();
        };
        rows.push({select, img, label:th.querySelector("span"),
          cells:[row.insertCell(), row.insertCell(), row.insertCell()]});
      });
      update();
    }

    draw.onclick = () => {
      const {rounds} = tournament(field, odds, true);
      const champion = rounds[3][0][0];
      const heading = document.createElement("h3");
      heading.setAttribute("role", "status");
      heading.textContent = describe(champion) + " wins this simulation";
      const caption = document.createElement("p");
      caption.className = "caption";
      caption.textContent = "The percentages below are the winners’ chances before each matchup.";
      results.replaceChildren(heading, caption);
      rounds.forEach((games, i) => {
        const title = document.createElement("h4");
        title.textContent = ["First round", "Quarterfinals", "Semifinals", "Championship"][i];
        results.append(title);
        games.forEach(([winner, loser, chance]) => {
          const game = document.createElement("div");
          const label = document.createElement("span");
          label.textContent = describe(winner) + " beat " + describe(loser);
          const probability = document.createElement("span");
          probability.textContent = percent(chance);
          game.append(label, probability);
          results.append(game);
        });
      });
      draw.textContent = "Simulate again";
    };
    get(".br-reset").onclick = () => {
      field.forEach((_, i) => { field[i] = i; });
      update();
    };
    details.ontoggle = init;
    details.open = Boolean(open);
    init();
  };
})();
