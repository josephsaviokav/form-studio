import { Client, handle_file } from '@gradio/client';

const SPACE = 'https://tencent-hunyuan3d-2.hf.space';

// This public Space exposes the untextured mesh as the first File output.
export async function generateHostedShape(image, quality, report, signal) {
  const client = await Client.connect(SPACE, { events: ['status', 'data'] });
  let job;
  const cancel = () => { job?.cancel(); client.close(); };
  try {
    signal.throwIfAborted();
    signal.addEventListener('abort', cancel, { once: true });
    const steps = { draft: 5, standard: 15, high: 30 }[quality] ?? 15;
    job = client.submit('/shape_generation', [
      '', handle_file(image), null, null, null, null,
      steps, 5, 1234, 256, true, 8000, false,
    ]);
    let file;
    for await (const event of job) {
      signal.throwIfAborted();
      if (event.type === 'data') file = event.data?.[0]?.value ?? event.data?.[0];
      if (event.type !== 'status') continue;
      if (event.stage === 'error') throw new Error(event.message || 'The free Space is unavailable. Try again later.');
      if (event.stage === 'pending') report('Queued on Hugging Face…');
      if (event.stage === 'generating') report('Generating hosted mesh…');
    }
    signal.throwIfAborted();
    if (!file?.url) throw new Error('The hosted job ended without a mesh. Please try again later.');
    report('Downloading generated mesh…');
    const url = new URL(file.url, SPACE);
    if (url.origin !== SPACE) throw new Error('The Space returned an unexpected file location.');
    const response = await fetch(url, { signal });
    if (!response.ok) throw new Error('The mesh download failed (HTTP ' + response.status + ').');
    const buffer = await response.arrayBuffer();
    if (buffer.byteLength < 20 || new DataView(buffer).getUint32(0, true) !== 0x46546c67) {
      throw new Error('The Space returned an invalid GLB file.');
    }
    return buffer;
  } finally {
    signal.removeEventListener('abort', cancel);
    client.close();
  }
}

