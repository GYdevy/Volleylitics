const CLUB_TEAMS = [
  ["all", "All teams"],
  ["liga-leumit-men", "Liga Leumit Men"],
  ["liga-leumit-women", "Liga Leumit Women"],
  ["juniors", "Juniors"],
  ["liga-a", "Liga A"],
];

const ACTIVE_CLASSES = [
  "border-primary/60",
  "bg-primary/15",
  "text-foreground",
  "shadow-glow",
];
const INACTIVE_CLASSES = [
  "border-border",
  "bg-surface",
  "text-muted-foreground",
  "hover:text-foreground",
  "hover:bg-surface-hover",
];

let selectedTeam = "all";
let matchTeams = new Map();
let updateQueued = false;

function teamLabel(teamId) {
  return CLUB_TEAMS.find(([id]) => id === teamId)?.[1] ?? teamId;
}

function setButtonState(button, active) {
  button.classList.remove(...ACTIVE_CLASSES, ...INACTIVE_CLASSES);
  button.classList.add(...(active ? ACTIVE_CLASSES : INACTIVE_CLASSES));
  button.setAttribute("aria-pressed", String(active));
}

function matchIdFromLink(link) {
  return link.getAttribute("href")?.match(/\/match\/([^/?#]+)/)?.[1] ?? null;
}

function addTeamBadge(link, teamId) {
  const image = link.querySelector("img");
  const imageFrame = image?.parentElement;
  if (!imageFrame || imageFrame.querySelector("[data-club-team-badge]")) return;
  const badge = document.createElement("span");
  badge.dataset.clubTeamBadge = teamId;
  badge.className =
    "absolute left-3 top-3 rounded-full border border-primary/40 bg-background/85 px-2.5 py-1 text-[10px] uppercase tracking-[0.14em] text-foreground backdrop-blur-sm";
  badge.textContent = teamLabel(teamId);
  imageFrame.append(badge);
}

function applyTeamFilter() {
  updateQueued = false;
  if (!location.hash.match(/^#\/?$/)) return;

  const links = [...document.querySelectorAll('a[href*="/match/"]')].filter((link) =>
    link.querySelector("img")
  );
  let shown = 0;
  let grid = null;
  for (const link of links) {
    const matchId = matchIdFromLink(link);
    if (!matchId) continue;
    const teamId = matchTeams.get(matchId) ?? "liga-leumit-men";
    addTeamBadge(link, teamId);
    const card = link.parentElement;
    if (!card) continue;
    grid ??= card.parentElement;
    const visible = selectedTeam === "all" || teamId === selectedTeam;
    card.hidden = !visible;
    if (visible) shown += 1;
  }

  if (!grid) return;
  let empty = grid.parentElement?.querySelector("[data-team-filter-empty]");
  if (!empty) {
    empty = document.createElement("div");
    empty.dataset.teamFilterEmpty = "";
    empty.className = "panel p-8 text-center text-sm text-muted-foreground";
    grid.after(empty);
  }
  empty.hidden = shown > 0;
  const emptyMessage = `No ${teamLabel(selectedTeam)} matches have been published yet.`;
  if (empty.textContent !== emptyMessage) empty.textContent = emptyMessage;
}

function mountTeamControls() {
  updateQueued = false;
  if (!location.hash.match(/^#\/?$/) || document.querySelector("[data-club-team-filter]")) {
    applyTeamFilter();
    return;
  }
  const venueLabel = [...document.querySelectorAll("span")].find(
    (element) => element.textContent?.trim().toLowerCase() === "venue"
  );
  const venueGroup = venueLabel?.parentElement;
  const panel = venueGroup?.parentElement;
  if (!venueGroup || !panel) return;

  const group = document.createElement("div");
  group.dataset.clubTeamFilter = "";
  group.className = "flex items-center gap-2 flex-wrap basis-full";

  const label = document.createElement("span");
  label.className = "text-[10px] uppercase tracking-[0.2em] text-muted-foreground mr-1";
  label.textContent = "Club team";
  group.append(label);

  for (const [teamId, labelText] of CLUB_TEAMS) {
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.teamId = teamId;
    button.className = "pill border text-xs gap-1.5";
    button.textContent = labelText;
    setButtonState(button, teamId === selectedTeam);
    button.addEventListener("click", () => {
      selectedTeam = teamId;
      group.querySelectorAll("button").forEach((candidate) =>
        setButtonState(candidate, candidate.dataset.teamId === selectedTeam)
      );
      applyTeamFilter();
    });
    group.append(button);
  }
  panel.insertBefore(group, venueGroup);
  applyTeamFilter();
}

function scheduleUpdate() {
  if (updateQueued) return;
  updateQueued = true;
  setTimeout(mountTeamControls, 0);
}

async function loadMatchTeams() {
  const response = await fetch("./data/matches/index.json");
  if (!response.ok) throw new Error(`Could not load match catalog (${response.status})`);
  const seasons = await response.json();
  matchTeams = new Map(
    seasons.flatMap((season) =>
      season.matches.map((match) => [match.id, match.clubTeam ?? "liga-leumit-men"])
    )
  );
  mountTeamControls();
}

new MutationObserver(scheduleUpdate).observe(document.getElementById("root"), {
  childList: true,
  subtree: true,
});
window.addEventListener("hashchange", scheduleUpdate);
loadMatchTeams().catch((error) => console.error("Club-team filter:", error));
