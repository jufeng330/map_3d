(function () {
  const PLY_TYPE_INFO = {
    char: { size: 1, getter: 'getInt8' },
    int8: { size: 1, getter: 'getInt8' },
    uchar: { size: 1, getter: 'getUint8' },
    uint8: { size: 1, getter: 'getUint8' },
    short: { size: 2, getter: 'getInt16' },
    int16: { size: 2, getter: 'getInt16' },
    ushort: { size: 2, getter: 'getUint16' },
    uint16: { size: 2, getter: 'getUint16' },
    int: { size: 4, getter: 'getInt32' },
    int32: { size: 4, getter: 'getInt32' },
    uint: { size: 4, getter: 'getUint32' },
    uint32: { size: 4, getter: 'getUint32' },
    float: { size: 4, getter: 'getFloat32' },
    float32: { size: 4, getter: 'getFloat32' },
    double: { size: 8, getter: 'getFloat64' },
    float64: { size: 8, getter: 'getFloat64' }
  };

  const GAUSSIAN_REQUIRED_PROPERTIES = [
    'x', 'y', 'z',
    'scale_0', 'scale_1', 'scale_2',
    'rot_0', 'rot_1', 'rot_2', 'rot_3',
    'f_dc_0', 'f_dc_1', 'f_dc_2',
    'opacity'
  ];

  function parsePlyHeader(buffer) {
    const headerBytes = new Uint8Array(buffer.slice(0, Math.min(buffer.byteLength, 65536)));
    const headerText = new TextDecoder('utf-8').decode(headerBytes);
    const endIndex = headerText.indexOf('end_header');
    if (endIndex === -1) {
      throw new Error('PLY 缺少 end_header');
    }

    const endLineIndex = headerText.indexOf('\n', endIndex);
    const headerLength = endLineIndex === -1 ? endIndex + 'end_header'.length : endLineIndex + 1;
    const header = headerText.slice(0, headerLength).replace(/\r/g, '');
    const lines = header.split('\n').filter(Boolean);

    if (!lines[0] || lines[0].trim() !== 'ply') {
      throw new Error('不是合法的 PLY 文件');
    }

    if (!lines.some((line) => line.trim() === 'format binary_little_endian 1.0')) {
      throw new Error('仅支持 binary_little_endian PLY');
    }

    let vertexCount = 0;
    let inVertexElement = false;
    const properties = [];

    for (const line of lines) {
      const parts = line.trim().split(/\s+/);
      if (!parts.length) {
        continue;
      }
      if (parts[0] === 'element') {
        inVertexElement = parts[1] === 'vertex';
        if (inVertexElement) {
          vertexCount = Number(parts[2] || 0);
        }
        continue;
      }
      if (parts[0] === 'property' && inVertexElement) {
        if (parts[1] === 'list') {
          throw new Error('当前不支持带 list 属性的 vertex PLY');
        }
        properties.push({ type: parts[1], name: parts[2] });
      }
    }

    if (!vertexCount || !properties.length) {
      throw new Error('PLY vertex 元数据不完整');
    }

    return { headerLength, vertexCount, properties };
  }

  function buildPropertyLayout(properties) {
    const propertyLayout = [];
    let stride = 0;

    for (const property of properties) {
      const info = PLY_TYPE_INFO[property.type];
      if (!info) {
        throw new Error(`不支持的 PLY 属性类型: ${property.type}`);
      }
      propertyLayout.push({ ...property, ...info, offset: stride });
      stride += info.size;
    }

    return { propertyLayout, stride };
  }

  function getPropertyReader(dataView, layoutByName, rowOffset, name, fallback = 0) {
    const property = layoutByName.get(name);
    if (!property) {
      return fallback;
    }
    return dataView[property.getter](rowOffset + property.offset, true);
  }

  function clamp01(value) {
    return Math.min(Math.max(value, 0), 1);
  }

  function sigmoid(value) {
    return 1 / (1 + Math.exp(-value));
  }

  function shDcToRgb(value) {
    return clamp01(0.5 + 0.28209479177387814 * value);
  }

  function computeBounds(positions) {
    if (!positions.length) {
      return null;
    }

    let minX = Number.POSITIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let minZ = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;
    let maxZ = Number.NEGATIVE_INFINITY;

    for (const point of positions) {
      minX = Math.min(minX, point.x);
      minY = Math.min(minY, point.y);
      minZ = Math.min(minZ, point.z);
      maxX = Math.max(maxX, point.x);
      maxY = Math.max(maxY, point.y);
      maxZ = Math.max(maxZ, point.z);
    }

    return {
      minX,
      minY,
      minZ,
      maxX,
      maxY,
      maxZ
    };
  }

  function detectMode(propertyLayout) {
    const names = new Set(propertyLayout.map((property) => property.name));
    const isGaussian = GAUSSIAN_REQUIRED_PROPERTIES.every((name) => names.has(name));
    return isGaussian ? 'gaussian' : 'points';
  }

  function inspectGaussianPly(buffer) {
    const { vertexCount, properties } = parsePlyHeader(buffer);
    const { propertyLayout } = buildPropertyLayout(properties);
    return {
      mode: detectMode(propertyLayout),
      vertexCount,
      properties: propertyLayout.map((property) => property.name)
    };
  }

  function parseGaussianPly(buffer) {
    const { headerLength, vertexCount, properties } = parsePlyHeader(buffer);
    const { propertyLayout, stride } = buildPropertyLayout(properties);
    const dataView = new DataView(buffer, headerLength);
    const layoutByName = new Map(propertyLayout.map((property) => [property.name, property]));
    const mode = detectMode(propertyLayout);
    const positions = new Array(vertexCount);
    const xValues = mode === 'gaussian' ? new Float32Array(vertexCount) : null;
    const yValues = mode === 'gaussian' ? new Float32Array(vertexCount) : null;
    const zValues = mode === 'gaussian' ? new Float32Array(vertexCount) : null;
    const colors = new Float32Array(vertexCount * 4);
    const scales = mode === 'gaussian' ? new Float32Array(vertexCount * 3) : null;
    const rotations = mode === 'gaussian' ? new Float32Array(vertexCount * 4) : null;
    const opacities = mode === 'gaussian' ? new Float32Array(vertexCount) : null;
    const sh = mode === 'gaussian' ? new Float32Array(vertexCount * 3) : null;
    const rawScale0 = mode === 'gaussian' ? new Float32Array(vertexCount) : null;
    const rawScale1 = mode === 'gaussian' ? new Float32Array(vertexCount) : null;
    const rawScale2 = mode === 'gaussian' ? new Float32Array(vertexCount) : null;
    const rawRot0 = mode === 'gaussian' ? new Float32Array(vertexCount) : null;
    const rawRot1 = mode === 'gaussian' ? new Float32Array(vertexCount) : null;
    const rawRot2 = mode === 'gaussian' ? new Float32Array(vertexCount) : null;
    const rawRot3 = mode === 'gaussian' ? new Float32Array(vertexCount) : null;
    const rawDc0 = mode === 'gaussian' ? new Float32Array(vertexCount) : null;
    const rawDc1 = mode === 'gaussian' ? new Float32Array(vertexCount) : null;
    const rawDc2 = mode === 'gaussian' ? new Float32Array(vertexCount) : null;
    const rawOpacity = mode === 'gaussian' ? new Float32Array(vertexCount) : null;

    for (let index = 0; index < vertexCount; index += 1) {
      const rowOffset = index * stride;
      const x = getPropertyReader(dataView, layoutByName, rowOffset, 'x');
      const y = getPropertyReader(dataView, layoutByName, rowOffset, 'y');
      const z = getPropertyReader(dataView, layoutByName, rowOffset, 'z');
      positions[index] = { x, y, z };

      if (mode === 'gaussian') {
        xValues[index] = x;
        yValues[index] = y;
        zValues[index] = z;
        const scale0 = getPropertyReader(dataView, layoutByName, rowOffset, 'scale_0');
        const scale1 = getPropertyReader(dataView, layoutByName, rowOffset, 'scale_1');
        const scale2 = getPropertyReader(dataView, layoutByName, rowOffset, 'scale_2');
        const rot0 = getPropertyReader(dataView, layoutByName, rowOffset, 'rot_0', 1);
        const rot1 = getPropertyReader(dataView, layoutByName, rowOffset, 'rot_1', 0);
        const rot2 = getPropertyReader(dataView, layoutByName, rowOffset, 'rot_2', 0);
        const rot3 = getPropertyReader(dataView, layoutByName, rowOffset, 'rot_3', 0);
        const dc0 = getPropertyReader(dataView, layoutByName, rowOffset, 'f_dc_0', 0);
        const dc1 = getPropertyReader(dataView, layoutByName, rowOffset, 'f_dc_1', 0);
        const dc2 = getPropertyReader(dataView, layoutByName, rowOffset, 'f_dc_2', 0);
        const opacity = sigmoid(getPropertyReader(dataView, layoutByName, rowOffset, 'opacity', 1));

        rawScale0[index] = scale0;
        rawScale1[index] = scale1;
        rawScale2[index] = scale2;
        rawRot0[index] = rot0;
        rawRot1[index] = rot1;
        rawRot2[index] = rot2;
        rawRot3[index] = rot3;
        rawDc0[index] = dc0;
        rawDc1[index] = dc1;
        rawDc2[index] = dc2;
        rawOpacity[index] = getPropertyReader(dataView, layoutByName, rowOffset, 'opacity', 1);

        scales[(index * 3)] = Math.exp(scale0);
        scales[(index * 3) + 1] = Math.exp(scale1);
        scales[(index * 3) + 2] = Math.exp(scale2);

        rotations[(index * 4)] = rot0;
        rotations[(index * 4) + 1] = rot1;
        rotations[(index * 4) + 2] = rot2;
        rotations[(index * 4) + 3] = rot3;

        sh[(index * 3)] = dc0;
        sh[(index * 3) + 1] = dc1;
        sh[(index * 3) + 2] = dc2;
        opacities[index] = opacity;

        colors[(index * 4)] = shDcToRgb(dc0);
        colors[(index * 4) + 1] = shDcToRgb(dc1);
        colors[(index * 4) + 2] = shDcToRgb(dc2);
        colors[(index * 4) + 3] = opacity;
      } else {
        const red = layoutByName.has('red') ? getPropertyReader(dataView, layoutByName, rowOffset, 'red') / 255 : 0.976;
        const green = layoutByName.has('green') ? getPropertyReader(dataView, layoutByName, rowOffset, 'green') / 255 : 0.451;
        const blue = layoutByName.has('blue') ? getPropertyReader(dataView, layoutByName, rowOffset, 'blue') / 255 : 0.086;
        colors[(index * 4)] = clamp01(red);
        colors[(index * 4) + 1] = clamp01(green);
        colors[(index * 4) + 2] = clamp01(blue);
        colors[(index * 4) + 3] = 0.92;
      }
    }

    return {
      mode,
      vertexCount,
      bounds: computeBounds(positions),
      positions,
      x: xValues,
      y: yValues,
      z: zValues,
      colors,
      scales,
      rotations,
      opacities,
      sh,
      rawScale0,
      rawScale1,
      rawScale2,
      rawRot0,
      rawRot1,
      rawRot2,
      rawRot3,
      rawDc0,
      rawDc1,
      rawDc2,
      rawOpacity,
      properties: propertyLayout.map((property) => property.name)
    };
  }

  window.inspectGaussianPly = inspectGaussianPly;
  window.parseGaussianPly = parseGaussianPly;
})();
