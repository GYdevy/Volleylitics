(() => {
  const style = document.createElement('style');
  style.textContent = `
    .markdown-body img { cursor: zoom-in; }
    .markdown-body img:focus-visible { outline: 3px solid var(--blue); outline-offset: 4px; }
    .image-preview { width: min(96vw, 1600px); max-width: 96vw; height: 94vh; max-height: 94vh; padding: 0; border: 1px solid #30363d; border-radius: 12px; background: #10151c; color: #c9d1d9; }
    .image-preview::backdrop { background: rgba(0,0,0,.85); }
    .image-preview-toolbar { display:flex; align-items:center; gap:12px; padding:12px 16px; border-bottom:1px solid #30363d; }
    .image-preview-caption { flex:1; font-size:14px; }
    .image-preview-body { height:calc(100% - 64px); overflow:auto; display:grid; place-items:start center; padding:12px; box-sizing:border-box; }
    .image-preview-body img { width:auto; height:auto; max-width:100%; max-height:calc(94vh - 88px); object-fit:contain; cursor:zoom-in; }
    .image-preview-body.is-original img { max-width:none; max-height:none; cursor:zoom-out; }
  `;
  document.head.append(style);
  const dialog = document.createElement('dialog');
  dialog.className = 'image-preview';
  dialog.setAttribute('aria-label', 'Expanded image');
  dialog.innerHTML = `<div class="image-preview-toolbar"><span class="image-preview-caption"></span><button type="button" class="image-preview-zoom">Original size</button><button type="button" class="image-preview-close" aria-label="Close image">Close</button></div><div class="image-preview-body"><img alt=""></div>`;
  document.body.append(dialog);
  const image = dialog.querySelector('img');
  const body = dialog.querySelector('.image-preview-body');
  const zoom = dialog.querySelector('.image-preview-zoom');
  const close = dialog.querySelector('.image-preview-close');
  const caption = dialog.querySelector('.image-preview-caption');
  let trigger = null;

  function toggleSize() {
    const original = body.classList.toggle('is-original');
    zoom.textContent = original ? 'Fit to window' : 'Original size';
  }

  function open(source) {
    trigger = source;
    image.src = source.currentSrc || source.src;
    image.alt = source.alt;
    caption.textContent = source.alt;
    body.classList.remove('is-original');
    zoom.textContent = 'Original size';
    dialog.showModal();
    close.focus();
  }

  function prepareImages() {
    for (const source of document.querySelectorAll('.markdown-body img:not([data-image-preview])')) {
      source.dataset.imagePreview = 'true';
      source.tabIndex = 0;
      source.setAttribute('role', 'button');
      source.setAttribute('aria-label', `Expand image: ${source.alt}`);
      source.title = 'Click to expand';
      source.addEventListener('click', () => open(source));
      source.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          open(source);
        }
      });
    }
  }
  window.prepareWriteupImages = prepareImages;
  prepareImages();
  image.addEventListener('click', toggleSize);
  zoom.addEventListener('click', toggleSize);
  close.addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => {
    if (event.target === dialog) dialog.close();
  });
  dialog.addEventListener('close', () => trigger?.focus());
})();
