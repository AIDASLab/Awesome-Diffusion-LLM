(() => {
  "use strict";

  const catalog = globalThis.diffusionCatalog;
  const elements = Object.fromEntries(
    ["area", "topic", "year", "venue", "code", "sort", "search", "clear", "status",
      "map-grid", "paper-list", "pagination", "resource-list", "paper-count", "area-count",
      "year-span", "update", "library-title", "scope-note"].map((id) => [id, document.getElementById(id)]),
  );
  if (!catalog) {
    elements.status.textContent = "The paper catalog could not load. Read the full survey on GitHub.";
    elements.status.append(" ", link("Open the README", "https://github.com/AIDASLab/Awesome-Diffusion-LLM#readme"));
    return;
  }

  const descriptions = {
    1: "Field overviews, tutorials, and introductory surveys.",
    2: "Discrete and continuous diffusion, adaptation, and hybrid models.",
    3: "Planning, reasoning, alignment, and reinforcement learning.",
    4: "Token ordering, commitment, remasking, and generation length.",
    5: "Caching, sampling, compression, serving, and speculative decoding.",
    6: "Vision and language, robotic action, and world modeling.",
    7: "Tool use, agent evaluation, and multi-step workflows.",
    8: "Theory, evaluation, guidance, and downstream applications.",
    9: "Foundational work on discrete and continuous diffusion.",
  };
  const scopes = {
    "5.5": "This topic covers decoding methods that develop or evaluate an active diffusion language drafter or verifier.",
    "6.2": "This topic covers VLA models with diffusion language backbones or discrete action diffusion.",
    "6.3": "This topic covers discrete diffusion over driving trajectories, actions, and tokenized world states.",
  };
  const areas = new Map(catalog.areas.map((area) => [area.id, area]));
  const topics = new Map();
  for (const area of catalog.areas) {
    for (const topic of area.topics) {
      topics.set(topic.id, { label: topic.label, area: area.id });
      for (const subgroup of topic.subgroups) {
        topics.set(subgroup.id, { label: subgroup.label, area: area.id, parent: topic.id });
      }
    }
  }

  const count = new Intl.NumberFormat("en");
  const month = new Intl.DateTimeFormat("en", { month: "short", year: "numeric", timeZone: "UTC" });
  const years = [...new Set(catalog.papers.map((paper) => paper.date.slice(0, 4)))].sort().reverse();
  const venues = [...new Set(catalog.papers.map((paper) => paper.venue))].sort((a, b) => a.localeCompare(b));
  const pageSize = 20;
  const defaults = { q: "", area: "", topic: "", year: "", venue: "", code: false, sort: "newest", page: 1 };
  const areaCounts = new Map(catalog.areas.map((area) => [area.id, 0]));
  const papers = catalog.papers.map((paper, order) => {
    const paperAreas = new Set(paper.placements.map((placement) => placement.area));
    for (const id of paperAreas) areaCounts.set(id, areaCounts.get(id) + 1);
    const search = normalize([
      paper.id, paper.date, paper.venue,
      ...paper.placements.flatMap((placement) => [
        placement.title, placement.remark, areas.get(placement.area).label, placementLabel(placement),
      ]),
    ].join(" "));
    const hasCode = paper.placements.some((placement) =>
      placement.links.some((item) => /code|implementation|github/i.test(item.label))
      || (paper.venue === "Repo" && new URL(placement.url).hostname === "github.com"));
    return { ...paper, order, search, hasCode };
  });
  const mapButtons = new Map();
  const ordered = {
    newest: [...papers].sort((a, b) => b.date.localeCompare(a.date) || a.order - b.order),
    oldest: [...papers].sort((a, b) => a.date.localeCompare(b.date) || a.order - b.order),
    title: [...papers].sort((a, b) => a.title.localeCompare(b.title)),
  };
  let state = readState();

  function make(tag, className = "", text = "") {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text) element.textContent = text;
    return element;
  }

  function link(text, href, className = "") {
    const element = make("a", className, text);
    element.href = href;
    return element;
  }

  function button(text, className, onClick) {
    const element = make("button", className, text);
    element.type = "button";
    element.addEventListener("click", onClick);
    return element;
  }

  function normalize(value) {
    return value.toLowerCase().normalize("NFKD").replace(/\p{Diacritic}/gu, "").replace(/[\u2010-\u2015]/g, "-");
  }

  function displayVenue(venue) {
    return venue.toLowerCase() === "arxiv" ? "arXiv" : venue;
  }

  function placementLabel(placement) {
    return topics.get(placement.subgroup || placement.topic)?.label ?? areas.get(placement.area).label;
  }

  function readState() {
    const query = new URLSearchParams(location.search);
    const area = areas.has(query.get("area")) ? query.get("area") : "";
    const topic = topics.get(query.get("topic"));
    const page = Number.parseInt(query.get("page"), 10);
    return {
      q: query.get("q")?.slice(0, 240) ?? "",
      area,
      topic: topic && (!area || topic.area === area) ? query.get("topic") : "",
      year: years.includes(query.get("year")) ? query.get("year") : "",
      venue: venues.includes(query.get("venue")) ? query.get("venue") : "",
      code: query.get("code") === "1",
      sort: Object.hasOwn(ordered, query.get("sort")) ? query.get("sort") : "newest",
      page: page > 0 ? page : 1,
    };
  }

  function updateUrl(hash = location.hash, replace = true) {
    const url = new URL(location.href);
    const query = new URLSearchParams();
    for (const [key, defaultValue] of Object.entries(defaults)) {
      if (state[key] !== defaultValue) query.set(key, key === "code" ? "1" : state[key]);
    }
    url.search = query.toString();
    url.hash = hash;
    if (url.href !== location.href) {
      if (replace) history.replaceState(null, "", url);
      else history.pushState(null, "", url);
    }
  }

  function matchesPlacement(placement) {
    return (!state.area || state.area === placement.area)
      && (!state.topic || state.topic === placement.topic || state.topic === placement.subgroup);
  }

  function selectArea(id, topic = "", fromMap = false) {
    const previous = fromMap ? defaults : state;
    state = { ...previous, area: id, topic, page: 1 };
    syncFilters();
    renderResults();
    updateUrl("#library", false);
    elements["library-title"].focus({ preventScroll: true });
    document.getElementById("library").scrollIntoView();
  }

  function renderMap() {
    const maximum = Math.max(...areaCounts.values());
    for (const area of catalog.areas) {
      const total = areaCounts.get(area.id);
      const card = button("", "map-card", () => selectArea(area.id, "", true));
      card.setAttribute("aria-label", "Browse " + area.label + ", " + count.format(total) + " papers");
      card.setAttribute("aria-pressed", "false");
      const foot = make("span", "map-card-foot");
      const bar = make("span", "meter");
      bar.setAttribute("aria-hidden", "true");
      const fill = make("i");
      fill.style.width = 100 * total / maximum + "%";
      bar.append(fill);
      foot.append(make("span", "map-count", count.format(total) + " papers"), bar);
      card.append(make("span", "map-card-title", area.label));
      if (descriptions[area.id]) card.append(make("span", "map-description", descriptions[area.id]));
      card.append(foot);
      elements["map-grid"].append(card);
      mapButtons.set(area.id, card);
    }
  }

  function showSummary() {
    elements["paper-count"].textContent = count.format(papers.length);
    elements["area-count"].textContent = count.format(areas.size);
    const minYear = years.at(-1);
    const maxYear = years[0];
    elements["year-span"].textContent = minYear === maxYear ? maxYear : minYear + "–" + maxYear;
    if (catalog.updated) elements.update.textContent = "Updated " + catalog.updated;

    for (const resource of catalog.resources) {
      const item = make("li");
      item.append(link(resource.label, resource.url));
      for (const extra of resource.links) item.append(link(extra.label, extra.url, "extra-link"));
      elements["resource-list"].append(item);
    }
  }

  function options(select, placeholder, values) {
    select.replaceChildren(new Option(placeholder, ""));
    for (const [value, label] of values) select.add(new Option(label, value));
  }

  function syncFilters() {
    const topicOptions = [];
    for (const [id, topic] of topics) {
      if (!state.area || state.area === topic.area) {
        topicOptions.push([id, topic.parent ? topics.get(topic.parent).label + " · " + topic.label : topic.label]);
      }
    }
    options(elements.topic, "All subtopics", topicOptions);
    elements.topic.disabled = !topicOptions.length;
    for (const name of ["area", "topic", "year", "venue", "sort"]) elements[name].value = state[name];
    elements.search.value = state.q;
    elements.code.checked = state.code;
    for (const [id, card] of mapButtons) card.setAttribute("aria-pressed", String(state.area === id));
  }

  function publicationDate(date) {
    const time = new Date(date.replace(".", "-") + "-01T00:00:00Z");
    const label = make("time", "", month.format(time));
    label.dateTime = date.replace(".", "-");
    return label;
  }

  function paperRow(paper) {
    const chosen = paper.placements.find(matchesPlacement) ?? paper.placements[0];
    const row = make("li", "paper");
    const meta = make("div", "paper-meta");
    meta.append(publicationDate(paper.date), make("span", "venue-tag", displayVenue(paper.venue)));
    const copy = make("div");
    const title = make("h3");
    title.append(link(chosen.title, chosen.url));
    copy.append(title);
    if (chosen.remark) copy.append(make("p", "remark", chosen.remark));
    const actions = make("div", "paper-actions");
    for (const placement of new Map(paper.placements.map((item) => [item.subgroup || item.topic || item.area, item])).values()) {
      actions.append(button(placementLabel(placement), "topic-chip", () =>
        selectArea(placement.area, placement.subgroup || placement.topic)));
    }
    const links = new Map(paper.placements.flatMap((item) => item.links).map((item) => [item.url, item]));
    for (const item of links.values()) actions.append(link(item.label, item.url, "extra-link"));
    copy.append(actions);
    if (paper.placements.length > 1) {
      const details = make("details", "placements");
      details.append(make("summary", "", "Notes by section"));
      const notes = make("ul");
      for (const placement of paper.placements) {
        const item = make("li");
        const label = make("b", "", placementLabel(placement));
        item.append(label, " · ");
        if (placement.title !== chosen.title) item.append(link(placement.title, placement.url), " · ");
        item.append(placement.remark);
        notes.append(item);
      }
      details.append(notes);
      copy.append(details);
    }
    row.append(meta, copy);
    return row;
  }

  function changePage(page) {
    state.page = page;
    renderResults();
    updateUrl("#library", false);
    elements.status.focus({ preventScroll: true });
    elements.search.scrollIntoView({ block: "start" });
  }

  function pagination(pages) {
    const nav = elements.pagination;
    nav.replaceChildren();
    if (pages <= 1) return;
    const previous = button("Previous", "", () => changePage(state.page - 1));
    previous.disabled = state.page === 1;
    nav.append(previous);
    const items = [...new Set([1, state.page - 1, state.page, state.page + 1, pages])]
      .filter((page) => page >= 1 && page <= pages).sort((a, b) => a - b);
    let last = 0;
    for (const page of items) {
      if (last && page - last > 1) nav.append(make("span", "", "…"));
      const number = button(String(page), "", () => changePage(page));
      number.setAttribute("aria-label", "Page " + page);
      if (page === state.page) number.setAttribute("aria-current", "page");
      nav.append(number);
      last = page;
    }
    const next = button("Next", "", () => changePage(state.page + 1));
    next.disabled = state.page === pages;
    nav.append(next);
  }

  function renderResults() {
    const terms = normalize(state.q).trim().split(/\s+/).filter(Boolean);
    const results = ordered[state.sort].filter((paper) =>
      (!state.year || paper.date.startsWith(state.year))
      && (!state.venue || paper.venue === state.venue)
      && (!state.code || paper.hasCode)
      && paper.placements.some(matchesPlacement)
      && terms.every((term) => paper.search.includes(term)));
    const pages = Math.max(1, Math.ceil(results.length / pageSize));
    state.page = Math.min(state.page, pages);
    const first = (state.page - 1) * pageSize;
    const visible = results.slice(first, first + pageSize);
    const list = elements["paper-list"];
    const topic = topics.get(state.topic);
    const scope = scopes[topic?.parent ?? state.topic] ?? "";
    elements["scope-note"].textContent = scope;
    elements["scope-note"].hidden = !scope;
    for (const name of ["area", "topic", "year", "venue"]) {
      elements[name].title = elements[name].selectedOptions[0]?.text ?? "";
    }
    if (!visible.length) {
      list.replaceChildren(make("li", "empty", "No papers match these filters. Try a broader search."));
      elements.status.textContent = "0 papers";
    } else {
      list.replaceChildren(...visible.map(paperRow));
      const range = count.format(first + 1) + "–" + count.format(first + visible.length);
      elements.status.textContent = range + " of " + count.format(results.length) + (results.length === 1 ? " paper" : " papers");
    }
    pagination(pages);
  }

  function refresh() {
    state.page = 1;
    renderResults();
    updateUrl();
  }

  elements["library-title"].tabIndex = -1;
  elements.status.tabIndex = -1;
  options(elements.area, "All areas", catalog.areas.map(({ id, label }) => [id, label]));
  options(elements.year, "All years", years.map((year) => [year, year]));
  options(elements.venue, "All venues", venues.map((venue) => [venue, displayVenue(venue)]));
  elements.search.maxLength = 240;
  elements.search.addEventListener("input", () => {
    state.q = elements.search.value;
    refresh();
  });
  elements.area.addEventListener("change", () => {
    state.area = elements.area.value;
    state.topic = "";
    syncFilters();
    refresh();
  });
  for (const name of ["topic", "year", "venue", "sort"]) {
    elements[name].addEventListener("change", () => {
      state[name] = elements[name].value;
      refresh();
    });
  }
  elements.code.addEventListener("change", () => {
    state.code = elements.code.checked;
    refresh();
  });
  elements.clear.addEventListener("click", () => {
    state = { ...defaults };
    syncFilters();
    refresh();
  });
  window.addEventListener("popstate", () => {
    state = readState();
    syncFilters();
    renderResults();
  });
  renderMap();
  showSummary();
  syncFilters();
  renderResults();
})();
