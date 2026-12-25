// Players for the samples in samples.json (written by scripts/build_site.py), one at a time.
const PLAY = '<svg viewBox="0 0 14 14" aria-hidden="true"><path d="M3 1l10 6-10 6z"/></svg>';
const PAUSE = '<svg viewBox="0 0 14 14" aria-hidden="true"><path d="M2 1h3.5v12H2zM8.5 1H12v12H8.5z"/></svg>';
let playing = null;

function el(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.append(...children);
  return node;
}

function clock(seconds) {
  return `0:${String(Math.round(seconds)).padStart(2, '0')}`;
}

function player(file, label, tag) {
  const audio = new Audio();
  audio.preload = 'none';
  audio.src = file.src;

  const button = el('button', { type: 'button', 'aria-label': `Play ${label}` });
  button.innerHTML = PLAY;

  const n = file.bars.length;
  const wave = el('div', { class: 'wave', 'aria-hidden': 'true' });
  wave.innerHTML = `<svg viewBox="0 0 ${n} 44" preserveAspectRatio="none">${file.bars.map((bar, i) => {
    const height = Math.max(1, bar * 42);
    return `<rect x="${i + 0.2}" y="${22 - height / 2}" width="0.6" height="${height}"/>`;
  }).join('')}</svg>`;
  const rects = wave.querySelectorAll('rect');
  const time = el('time', {}, clock(file.seconds));

  const draw = () => {
    const done = (audio.currentTime / file.seconds) * n;
    rects.forEach((rect, i) => rect.classList.toggle('done', i < done));
    time.textContent = clock(audio.currentTime || file.seconds);
    if (!audio.paused) requestAnimationFrame(draw);
  };
  const start = () => {
    if (playing && playing !== audio) playing.pause();
    playing = audio;
    audio.play();
  };
  audio.addEventListener('play', () => { button.innerHTML = PAUSE; button.setAttribute('aria-label', `Pause ${label}`); draw(); });
  audio.addEventListener('pause', () => { button.innerHTML = PLAY; button.setAttribute('aria-label', `Play ${label}`); });
  audio.addEventListener('ended', () => { audio.currentTime = 0; draw(); });
  button.addEventListener('click', () => (audio.paused ? start() : audio.pause()));
  wave.addEventListener('click', (event) => {
    const box = wave.getBoundingClientRect();
    const target = ((event.clientX - box.left) / box.width) * file.seconds;
    const seek = () => { audio.currentTime = target; start(); };
    if (audio.readyState > 0) seek();
    else { audio.addEventListener('loadedmetadata', seek, { once: true }); audio.load(); }
  });

  const clip = el('div', { class: 'clip' });
  if (tag) clip.append(el('span', { class: 'tag' }, tag));
  clip.append(button, wave, time);
  return clip;
}

// The corrected text, with the words that the corpus text lacked marked as insertions.
function corrected(before, after) {
  const a = before.trim().split(/\s+/);
  const b = after.trim().split(/\s+/);
  const common = Array.from({ length: a.length + 1 }, () => new Array(b.length + 1).fill(0));
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      common[i][j] = a[i] === b[j] ? common[i + 1][j + 1] + 1 : Math.max(common[i + 1][j], common[i][j + 1]);
    }
  }
  const quote = el('blockquote', { lang: 'nl' });
  for (let i = 0, j = 0; j < b.length;) {
    if (i < a.length && a[i] === b[j]) { quote.append(`${b[j]} `); i++; j++; }
    else if (i < a.length && common[i + 1][j] >= common[i][j + 1]) i++;
    else { quote.append(el('ins', {}, b[j]), ' '); j++; }
  }
  return quote;
}

fetch('samples.json').then((response) => response.json()).then(({ voice, restored }) => {
  document.getElementById('voice').append(...voice.map((sample, i) => {
    const clip = player(sample, `sentence ${i + 1}`);
    clip.prepend(el('p', { class: 'text', lang: 'nl' }, sample.text));
    return clip;
  }));
  document.getElementById('restored').append(...restored.map((sample, i) => el('div', { class: 'pair' },
    corrected(sample.corpus_text, sample.corrected_text),
    player(sample.original, `clip ${i + 1}, original recording`, 'Original recording'),
    player(sample.restored, `clip ${i + 1}, restored`, 'Restored'))));
});

for (const button of document.querySelectorAll('.copy')) {
  button.addEventListener('click', async () => {
    await navigator.clipboard.writeText(button.previousElementSibling.textContent);
    button.textContent = 'Copied';
    setTimeout(() => { button.textContent = 'Copy'; }, 1500);
  });
}
