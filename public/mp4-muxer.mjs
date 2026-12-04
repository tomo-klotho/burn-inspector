/**
 * Minimal, spec-compliant, zero-dependency ISO-BMFF (.mp4) muxer for WebCodecs H.264 (`avc1`).
 * Supports arbitrary frame counts and >4GB files via 64-bit `co64` offsets.
 */

function u32be(v) {
  return [(v >>> 24) & 0xff, (v >>> 16) & 0xff, (v >>> 8) & 0xff, v & 0xff];
}

function u16be(v) {
  return [(v >>> 8) & 0xff, v & 0xff];
}

function u64be(v) {
  const hi = Math.floor(v / 4294967296);
  const lo = v >>> 0;
  return [...u32be(hi), ...u32be(lo)];
}

function ascii(str) {
  const out = new Uint8Array(str.length);
  for (let i = 0; i < str.length; i++) out[i] = str.charCodeAt(i) & 0x7f;
  return out;
}

function concatBytes(arrays) {
  let total = 0;
  for (const a of arrays) total += a.byteLength;
  const out = new Uint8Array(total);
  let offset = 0;
  for (const a of arrays) {
    out.set(a instanceof Uint8Array ? a : new Uint8Array(a), offset);
    offset += a.byteLength;
  }
  return out;
}

function box(type, ...payloads) {
  let payloadLen = 0;
  for (const p of payloads) payloadLen += p.byteLength;
  const total = 8 + payloadLen;
  const out = new Uint8Array(total);
  const hdr = u32be(total);
  out[0] = hdr[0];
  out[1] = hdr[1];
  out[2] = hdr[2];
  out[3] = hdr[3];
  out.set(ascii(type), 4);
  let offset = 8;
  for (const p of payloads) {
    out.set(p instanceof Uint8Array ? p : new Uint8Array(p), offset);
    offset += p.byteLength;
  }
  return out;
}

function fullBox(type, version, flags, ...payloads) {
  const vf = new Uint8Array([
    version & 0xff,
    (flags >>> 16) & 0xff,
    (flags >>> 8) & 0xff,
    flags & 0xff,
  ]);
  return box(type, vf, ...payloads);
}

export class Mp4VideoMuxer {
  constructor({ width, height, fps = 24, colorSpace = null }) {
    this.width = width;
    this.height = height;
    this.fps = fps;
    this.timescale = 90000;
    this.sampleDelta = Math.max(1, Math.round(this.timescale / fps));
    this.avcCDescription = null;
    this.colorSpace = colorSpace ? { ...colorSpace } : null;
    this.chunks = []; // { data: Uint8Array, isKey: boolean }
  }

  /**
   * 出力MP4の colr (nclx) ボックスに書き込むカラースペース情報を設定する。
   */
  setColorSpace(colorSpace) {
    this.colorSpace = colorSpace ? { ...colorSpace } : null;
  }

  addEncodedChunk(chunk, metadata) {
    if (metadata?.decoderConfig?.description && !this.avcCDescription) {
      const desc = metadata.decoderConfig.description;
      this.avcCDescription =
        desc instanceof Uint8Array
          ? desc.slice()
          : new Uint8Array(desc instanceof ArrayBuffer ? desc : desc.buffer.slice(desc.byteOffset, desc.byteOffset + desc.byteLength));
    }
    if (metadata?.decoderConfig?.colorSpace && !this.colorSpace) {
      const cs = metadata.decoderConfig.colorSpace;
      if (typeof cs.fullRange === 'boolean') {
        this.colorSpace = { ...cs };
      }
    }
    const buf = new Uint8Array(chunk.byteLength);
    chunk.copyTo(buf);
    this.chunks.push({
      data: buf,
      isKey: chunk.type === 'key',
    });
  }

  addRawSample(dataUint8, isKey, avcCBytes = null) {
    if (avcCBytes && !this.avcCDescription) {
      this.avcCDescription = new Uint8Array(avcCBytes);
    }
    this.chunks.push({
      data: new Uint8Array(dataUint8),
      isKey: Boolean(isKey),
    });
  }

  finalize() {
    if (this.chunks.length === 0) {
      throw new Error('No encoded video frames were added to muxer');
    }
    if (!this.avcCDescription) {
      throw new Error('Missing H.264 avcC decoder description metadata');
    }

    const ftyp = box(
      'ftyp',
      ascii('isom'),
      new Uint8Array(u32be(0x00000200)),
      ascii('isom'),
      ascii('iso2'),
      ascii('avc1'),
      ascii('mp41')
    );

    let mdatPayloadBytes = 0;
    for (const c of this.chunks) mdatPayloadBytes += c.data.byteLength;

    // Use 64-bit largesize header (16 bytes) for mdat so offsets are fixed & >4GB safe
    const mdatHeader = new Uint8Array(16);
    mdatHeader.set(u32be(1), 0);
    mdatHeader.set(ascii('mdat'), 4);
    mdatHeader.set(u64be(16 + mdatPayloadBytes), 8);

    const dataStartOffset = ftyp.byteLength + mdatHeader.byteLength;
    const sampleCount = this.chunks.length;
    const totalDuration = sampleCount * this.sampleDelta;

    const sampleSizes = new Uint8Array(4 + 4 + sampleCount * 4);
    sampleSizes.set(u32be(0), 0); // variable sample_size = 0
    sampleSizes.set(u32be(sampleCount), 4);

    const chunkOffsets = new Uint8Array(4 + sampleCount * 8);
    chunkOffsets.set(u32be(sampleCount), 0);

    const keyIndices = [];
    let runningOffset = dataStartOffset;

    for (let i = 0; i < sampleCount; i++) {
      const len = this.chunks[i].data.byteLength;
      sampleSizes.set(u32be(len), 8 + i * 4);
      chunkOffsets.set(u64be(runningOffset), 4 + i * 8);
      runningOffset += len;
      if (this.chunks[i].isKey) keyIndices.push(i + 1);
    }

    const stsd = this.#buildStsd();
    const stts = fullBox(
      'stts',
      0,
      0,
      new Uint8Array([
        ...u32be(1),
        ...u32be(sampleCount),
        ...u32be(this.sampleDelta),
      ])
    );

    const stssPayload = new Uint8Array(4 + keyIndices.length * 4);
    stssPayload.set(u32be(keyIndices.length), 0);
    for (let i = 0; i < keyIndices.length; i++) {
      stssPayload.set(u32be(keyIndices[i]), 4 + i * 4);
    }
    const stss = fullBox('stss', 0, 0, stssPayload);

    const stsc = fullBox(
      'stsc',
      0,
      0,
      new Uint8Array([
        ...u32be(1),
        ...u32be(1), // first_chunk
        ...u32be(1), // samples_per_chunk
        ...u32be(1), // sample_description_index
      ])
    );

    const stsz = fullBox('stsz', 0, 0, sampleSizes);
    const co64 = fullBox('co64', 0, 0, chunkOffsets);
    const stbl = box('stbl', stsd, stts, stss, stsc, stsz, co64);

    const vmhd = fullBox('vmhd', 0, 1, new Uint8Array(8));
    const urlBox = fullBox('url ', 0, 1);
    const dref = fullBox('dref', 0, 0, new Uint8Array(u32be(1)), urlBox);
    const dinf = box('dinf', dref);
    const minf = box('minf', vmhd, dinf, stbl);

    const mdhd = fullBox(
      'mdhd',
      0,
      0,
      new Uint8Array([
        ...u32be(0), // creation_time
        ...u32be(0), // modification_time
        ...u32be(this.timescale),
        ...u32be(totalDuration),
        0x55, 0xc4, // 'und' language
        0x00, 0x00,
      ])
    );

    const hdlr = fullBox(
      'hdlr',
      0,
      0,
      new Uint8Array(u32be(0)),
      ascii('vide'),
      new Uint8Array(12),
      ascii('VideoHandler\0')
    );

    const mdia = box('mdia', mdhd, hdlr, minf);
    const tkhd = this.#buildTkhd(totalDuration);
    const trak = box('trak', tkhd, mdia);
    const mvhd = this.#buildMvhd(totalDuration);
    const moov = box('moov', mvhd, trak);

    const blobParts = [ftyp, mdatHeader];
    for (const c of this.chunks) blobParts.push(c.data);
    blobParts.push(moov);

    return blobParts;
  }

  #buildStsd() {
    const avcC = box('avcC', this.avcCDescription);
    const colr = this.#buildColr();
    const compressorName = new Uint8Array(32); // empty pascal string
    const avc1Header = new Uint8Array([
      0, 0, 0, 0, 0, 0, // reserved
      ...u16be(1), // data_reference_index
      ...u16be(0), ...u16be(0), // pre_defined, reserved
      ...u32be(0), ...u32be(0), ...u32be(0), // pre_defined[3]
      ...u16be(this.width),
      ...u16be(this.height),
      ...u32be(0x00480000), // horizresolution 72 dpi
      ...u32be(0x00480000), // vertresolution 72 dpi
      ...u32be(0), // reserved
      ...u16be(1), // frame_count
      ...compressorName,
      ...u16be(0x0018), // depth = 24
      0xff, 0xff, // pre_defined = -1
    ]);
    const avc1 = colr ? box('avc1', avc1Header, avcC, colr) : box('avc1', avc1Header, avcC);
    return fullBox('stsd', 0, 0, new Uint8Array(u32be(1)), avc1);
  }

  /**
   * WebCodecs の VideoColorSpace 情報を ISO-BMFF colr ('nclx') ボックスに変換する。
   */
  #buildColr() {
    if (!this.colorSpace || typeof this.colorSpace.fullRange !== 'boolean') return null;
    const nclx = mapColorSpaceToNclx(this.colorSpace);
    const payload = new Uint8Array([
      ...ascii('nclx'),
      ...u16be(nclx.primaries),
      ...u16be(nclx.transfer),
      ...u16be(nclx.matrix),
      nclx.fullRange ? 0x80 : 0x00,
    ]);
    return box('colr', payload);
  }

  #buildTkhd(duration) {
    const identityMatrix = [
      ...u32be(0x00010000), ...u32be(0), ...u32be(0),
      ...u32be(0), ...u32be(0x00010000), ...u32be(0),
      ...u32be(0), ...u32be(0), ...u32be(0x40000000),
    ];
    return fullBox(
      'tkhd',
      0,
      0x000003, // track_enabled | track_in_movie
      new Uint8Array([
        ...u32be(0), // creation_time
        ...u32be(0), // modification_time
        ...u32be(1), // track_id
        ...u32be(0), // reserved
        ...u32be(duration),
        ...u32be(0), ...u32be(0), // reserved[2]
        ...u16be(0), // layer
        ...u16be(0), // alternate_group
        ...u16be(0), // volume = 0 for video
        ...u16be(0), // reserved
        ...identityMatrix,
        ...u32be(this.width << 16),
        ...u32be(this.height << 16),
      ])
    );
  }

  #buildMvhd(duration) {
    const identityMatrix = [
      ...u32be(0x00010000), ...u32be(0), ...u32be(0),
      ...u32be(0), ...u32be(0x00010000), ...u32be(0),
      ...u32be(0), ...u32be(0), ...u32be(0x40000000),
    ];
    return fullBox(
      'mvhd',
      0,
      0,
      new Uint8Array([
        ...u32be(0), // creation_time
        ...u32be(0), // modification_time
        ...u32be(this.timescale),
        ...u32be(duration),
        ...u32be(0x00010000), // rate = 1.0
        ...u16be(0x0100), // volume = 1.0
        ...u16be(0), ...u32be(0), ...u32be(0), // reserved
        ...identityMatrix,
        ...new Uint8Array(24), // pre_defined[6]
        ...u32be(2), // next_track_ID
      ])
    );
  }
}

const PRIMARIES_TO_CICP = {
  bt709: 1,
  bt470bg: 5,
  smpte170m: 6,
};

const TRANSFER_TO_CICP = {
  bt709: 1,
  smpte170m: 6,
  // エンコーダが明示した sRGB (iec61966-2-1) は ColorSync 等でのガンマ変化を防ぐためそのまま保持する
  'iec61966-2-1': 13,
  linear: 8,
  pq: 16,
  hlg: 18,
};

const MATRIX_TO_CICP = {
  bt709: 1,
  fcc: 4,
  bt470bg: 5,
  smpte170m: 6,
};

function resolveCicpValue(value, table, fallback) {
  if (typeof value === 'number' && Number.isFinite(value) && value > 0) {
    return value;
  }
  return table[value] ?? fallback;
}

function mapColorSpaceToNclx(cs) {
  return {
    primaries: resolveCicpValue(cs.primaries, PRIMARIES_TO_CICP, 1),
    transfer: resolveCicpValue(cs.transfer, TRANSFER_TO_CICP, 1),
    matrix: resolveCicpValue(cs.matrix, MATRIX_TO_CICP, 1),
    fullRange: Boolean(cs.fullRange),
  };
}

export { concatBytes };
