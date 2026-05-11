(function () {
  const PLAYCANVAS_MODULE_URL = '/playcanvas/playcanvas.mjs';
  const SPLAT_TRANSFORM_MODULE_URL = '/splat-transform/index.mjs';
  const PLY_ORIENTATION_DEGREES = { x: 0, y: 0, z: 180 };

  let modulesPromise = null;
  let runtimePromise = null;

  async function ensureModulesLoaded() {
    if (!modulesPromise) {
      console.info('[gsplat-runtime] loading modules', {
        playcanvas: PLAYCANVAS_MODULE_URL,
        splatTransform: SPLAT_TRANSFORM_MODULE_URL,
      });
      modulesPromise = Promise.all([
        import(PLAYCANVAS_MODULE_URL),
        import(SPLAT_TRANSFORM_MODULE_URL),
      ]).then(([pc, splatTransform]) => {
        console.info('[gsplat-runtime] modules loaded');
        return { pc, splatTransform };
      });
    }
    return modulesPromise;
  }

  function createCanvas() {
    const container = document.getElementById('cesiumContainer');
    if (!container) {
      throw new Error('缺少 cesiumContainer 容器');
    }
    container.style.position = container.style.position || 'relative';

    const canvas = document.createElement('canvas');
    canvas.style.position = 'absolute';
    canvas.style.inset = '0';
    canvas.style.width = '100%';
    canvas.style.height = '100%';
    canvas.style.pointerEvents = 'none';
    canvas.style.zIndex = '2';
    canvas.setAttribute('aria-hidden', 'true');
    container.appendChild(canvas);
    return { container, canvas };
  }

  async function createGraphicsDevice(pc, canvas) {
    return pc.createGraphicsDevice(canvas, {
      deviceTypes: ['webgl2'],
      antialias: false,
      depth: true,
      stencil: false,
      xrCompatible: false,
      powerPreference: 'high-performance',
      alpha: true,
      preserveDrawingBuffer: false,
    });
  }

  function createApp(pc, canvas, graphicsDevice) {
    class MinimalPCApp extends pc.AppBase {
      constructor(targetCanvas, targetGraphicsDevice) {
        super(targetCanvas);
        const appOptions = new pc.AppOptions();
        appOptions.graphicsDevice = targetGraphicsDevice;
        appOptions.componentSystems = [
          pc.RenderComponentSystem,
          pc.CameraComponentSystem,
          pc.LightComponentSystem,
          pc.GSplatComponentSystem,
        ];
        appOptions.resourceHandlers = [
          pc.RenderHandler,
          pc.TextureHandler,
          pc.CubemapHandler,
          pc.ContainerHandler,
          pc.GSplatHandler,
        ];
        this.init(appOptions);
      }
    }

    return new MinimalPCApp(canvas, graphicsDevice);
  }

  function resizeRuntime(runtime) {
    const rect = runtime.container.getBoundingClientRect();
    const pixelRatio = window.devicePixelRatio || 1;
    const width = Math.max(1, Math.round(rect.width * pixelRatio));
    const height = Math.max(1, Math.round(rect.height * pixelRatio));

    if (runtime.canvas.width === width && runtime.canvas.height === height) {
      return;
    }

    runtime.canvas.width = width;
    runtime.canvas.height = height;
    runtime.app.setCanvasResolution(runtime.pc.RESOLUTION_FIXED, width, height);
    runtime.app.renderNextFrame = true;
  }

  function getBaseUrl(filename) {
    if (!filename) {
      return window.location.href;
    }
    try {
      return new URL(filename, window.location.href).href.replace(/[^/]*$/, '');
    } catch {
      return window.location.href;
    }
  }

  function createMappedReadFileSystem(splatTransform, filename, blob) {
    class BlobReadStream extends splatTransform.ReadStream {
      constructor(sourceBlob, start, end) {
        super(end - start);
        this.blob = sourceBlob;
        this.offset = start;
        this.end = end;
      }

      async pull(target) {
        const remaining = this.end - this.offset;
        if (remaining <= 0) {
          return 0;
        }
        const bytesToRead = Math.min(target.length, remaining);
        const slice = this.blob.slice(this.offset, this.offset + bytesToRead);
        const arrayBuffer = await slice.arrayBuffer();
        target.set(new Uint8Array(arrayBuffer));
        this.offset += bytesToRead;
        this.bytesRead += bytesToRead;
        return bytesToRead;
      }
    }

    class BlobReadSource {
      constructor(sourceBlob) {
        this.blob = sourceBlob;
        this.size = sourceBlob.size;
        this.seekable = true;
        this.closed = false;
      }

      read(start = 0, end = this.size) {
        if (this.closed) {
          throw new Error('Source has been closed');
        }
        const clampedStart = Math.max(0, Math.min(start, this.size));
        const clampedEnd = Math.max(clampedStart, Math.min(end, this.size));
        const raw = new BlobReadStream(this.blob, clampedStart, clampedEnd);
        return new splatTransform.BufferedReadStream(raw, 4 * 1024 * 1024);
      }

      close() {
        this.closed = true;
      }
    }

    const baseUrl = getBaseUrl(filename);
    const urlFs = new splatTransform.UrlReadFileSystem(baseUrl);
    const normalizedFilename = String(filename || '').toLowerCase();
    console.info('[gsplat-runtime] create file system', { filename, baseUrl });

    return {
      async createSource(requestedFilename) {
        if (String(requestedFilename || '').toLowerCase() === normalizedFilename) {
          return new BlobReadSource(blob);
        }
        return urlFs.createSource(requestedFilename);
      }
    };
  }

  function dataTypeToGsplatType(dataType) {
    switch (dataType) {
      case 'float64':
        return 'double';
      case 'float32':
        return 'float';
      case 'int32':
        return 'int';
      case 'uint32':
        return 'uint';
      default:
        return dataType;
    }
  }

  function validateGsplatData(gsplatData) {
    const requiredProps = [
      'x', 'y', 'z',
      'scale_0', 'scale_1', 'scale_2',
      'rot_0', 'rot_1', 'rot_2', 'rot_3',
      'f_dc_0', 'f_dc_1', 'f_dc_2',
      'opacity',
    ];
    const missingProps = requiredProps.filter((name) => !gsplatData.getProp(name));
    if (missingProps.length) {
      throw new Error(`GSplatData 缺少关键属性: ${missingProps.join(', ')}`);
    }
  }

  function tableToGSplatData(pc, table) {
    const vertex = {
      name: 'vertex',
      count: table.numRows,
      properties: table.columns.map((column) => ({
        type: dataTypeToGsplatType(column.dataType),
        name: column.name,
        storage: column.data,
        byteSize: column.data.BYTES_PER_ELEMENT,
      }))
    };
    const gsplatData = new pc.GSplatData([vertex]);
    validateGsplatData(gsplatData);
    return gsplatData;
  }

  function calcBoundsFromGSplatData(pc, gsplatData) {
    const aabb = new pc.BoundingBox();
    if (!gsplatData.calcAabb(aabb)) {
      return null;
    }
    const center = aabb.center;
    const halfExtents = aabb.halfExtents;
    return {
      minX: center.x - halfExtents.x,
      minY: center.y - halfExtents.y,
      minZ: center.z - halfExtents.z,
      maxX: center.x + halfExtents.x,
      maxY: center.y + halfExtents.y,
      maxZ: center.z + halfExtents.z,
    };
  }

  function applyDefaultPlyOrientation(entity, filename) {
    if (String(filename || '').toLowerCase().endsWith('.ply')) {
      entity.setEulerAngles(PLY_ORIENTATION_DEGREES.x, PLY_ORIENTATION_DEGREES.y, PLY_ORIENTATION_DEGREES.z);
      return;
    }
    entity.setRotation(0, 0, 0, 1);
  }

  async function createRuntime() {
    const { pc, splatTransform } = await ensureModulesLoaded();
    const { container, canvas } = createCanvas();
    const graphicsDevice = await createGraphicsDevice(pc, canvas);
    const app = createApp(pc, canvas, graphicsDevice);

    app.autoRender = false;
    app.scene.clusteredLightingEnabled = false;
    app.scene.ambientLight = new pc.Color(1, 1, 1);
    app.scene.gsplat.splatBudget = 1000000;
    app.scene.gsplat.culling = true;
    app.scene.gsplat.radialSorting = false;
    app.graphicsDevice.maxPixelRatio = window.devicePixelRatio || 1;

    const cameraEntity = new pc.Entity('gsplat-camera');
    cameraEntity.addComponent('camera', {
      clearColor: new pc.Color(0, 0, 0, 0),
      clearColorBuffer: true,
      clearDepthBuffer: true,
      nearClip: 0.01,
      farClip: 10000000,
    });
    app.root.addChild(cameraEntity);

    const rootEntity = new pc.Entity('gsplat-root');
    app.root.addChild(rootEntity);

    const runtime = {
      pc,
      splatTransform,
      app,
      container,
      canvas,
      cameraEntity,
      rootEntity,
      resizeObserver: null,
      refCount: 0,
      destroyed: false,
    };

    resizeRuntime(runtime);
    runtime.resizeObserver = new ResizeObserver(() => {
      if (!runtime.destroyed) {
        resizeRuntime(runtime);
      }
    });
    runtime.resizeObserver.observe(container);
    app.start();
    console.info('[gsplat-runtime] runtime created', {
      width: canvas.width,
      height: canvas.height,
    });

    return runtime;
  }

  async function acquireRuntime() {
    if (!runtimePromise) {
      runtimePromise = createRuntime();
    }
    const runtime = await runtimePromise;
    runtime.refCount += 1;
    return runtime;
  }

  function releaseRuntime(runtime) {
    if (!runtime || runtime.destroyed) {
      return;
    }
    runtime.refCount = Math.max(0, runtime.refCount - 1);
    if (runtime.refCount > 0) {
      return;
    }

    runtime.destroyed = true;
    runtime.resizeObserver?.disconnect();
    runtime.app.destroy();
    runtime.canvas.remove();
    runtimePromise = null;
  }

  function finalizeLoadedTable(runtime, filename, inputFormat, table) {
    if (!table) {
      throw new Error('splat-transform 未返回数据表');
    }

    const lowerFilename = filename.toLowerCase();
    const isCompressedPly = lowerFilename.endsWith('.compressed.ply');
    if (inputFormat !== 'sog' && !isCompressedPly) {
      const indices = new Uint32Array(table.numRows);
      for (let index = 0; index < indices.length; index += 1) {
        indices[index] = index;
      }
      runtime.splatTransform.sortMortonOrder(table, indices);
      table.permuteRowsInPlace(indices);
      console.info('[gsplat-runtime] morton reorder applied', {
        filename,
        count: indices.length,
      });
    }

    const gsplatData = tableToGSplatData(runtime.pc, table);
    const bounds = calcBoundsFromGSplatData(runtime.pc, gsplatData);
    console.info('[gsplat-runtime] payload ready', {
      filename,
      vertexCount: table.numRows,
      hasBounds: !!bounds,
    });

    return {
      mode: 'gaussian',
      vertexCount: table.numRows,
      filename,
      gsplatData,
      bounds,
    };
  }

  async function loadGSplatFromBuffer(runtime, input) {
    const filename = String(input?.filename || 'point_cloud.ply');
    const blob = new Blob([input.buffer]);
    const fileSystem = createMappedReadFileSystem(runtime.splatTransform, filename, blob);
    const inputFormat = runtime.splatTransform.getInputFormat(filename);
    console.info('[gsplat-runtime] load buffer input', {
      filename,
      inputFormat,
      byteLength: input?.buffer?.byteLength,
    });

    const tables = await runtime.splatTransform.readFile({
      filename,
      inputFormat,
      options: {},
      params: [],
      fileSystem,
    });
    return finalizeLoadedTable(runtime, filename, inputFormat, tables[0]);
  }

  async function loadGSplatFromUrl(runtime, input) {
    const filename = String(input?.filename || 'point_cloud.ply');
    const url = new URL(String(input?.url || filename), window.location.href).href;
    const inputFormat = runtime.splatTransform.getInputFormat(filename);
    const fileSystem = new runtime.splatTransform.UrlReadFileSystem(getBaseUrl(url));
    console.info('[gsplat-runtime] load url input', {
      filename,
      url,
      inputFormat,
      baseUrl: getBaseUrl(url),
    });

    const tables = await runtime.splatTransform.readFile({
      filename: url,
      inputFormat,
      options: {},
      params: [],
      fileSystem,
    });
    return finalizeLoadedTable(runtime, filename, inputFormat, tables[0]);
  }

  async function loadGSplat(runtime, input) {
    if (input?.url && !input?.buffer) {
      return loadGSplatFromUrl(runtime, input);
    }
    return loadGSplatFromBuffer(runtime, input);
  }

  function createSplatResource(runtime, gsplatPayload, name) {
    const resource = new runtime.pc.GSplatResource(runtime.app.graphicsDevice, gsplatPayload.gsplatData);
    const entity = new runtime.pc.Entity(name || 'gsplat-entity');
    entity.addComponent('gsplat', {
      resource,
      unified: true,
    });
    applyDefaultPlyOrientation(entity, gsplatPayload.filename);
    entity.enabled = false;
    runtime.rootEntity.addChild(entity);
    console.info('[gsplat-runtime] resource created', {
      name: entity.name,
      visible: entity.enabled,
      hasComponent: !!entity.gsplat,
    });

    return { resource, entity };
  }

  function destroySplatResource(runtime, handle) {
    if (!runtime || !handle) {
      return;
    }
    handle.entity?.destroy();
    handle.resource?.destroy?.();
  }

  function syncCesiumCamera(runtime, Cesium, viewer, localFrame) {
    if (!runtime || runtime.destroyed) {
      return;
    }

    resizeRuntime(runtime);

    const pc = runtime.pc;
    const cesiumCamera = viewer.camera;
    const cameraComponent = runtime.cameraEntity.camera;
    const frustum = cesiumCamera.frustum;

    const cameraPosition = localFrame
      ? localFrame.worldToLocalPoint(cesiumCamera.positionWC)
      : {
          x: cesiumCamera.positionWC.x,
          y: cesiumCamera.positionWC.y,
          z: cesiumCamera.positionWC.z,
        };
    const cameraDirection = localFrame
      ? localFrame.worldToLocalVector(cesiumCamera.directionWC)
      : {
          x: cesiumCamera.directionWC.x,
          y: cesiumCamera.directionWC.y,
          z: cesiumCamera.directionWC.z,
        };
    const cameraUp = localFrame
      ? localFrame.worldToLocalVector(cesiumCamera.upWC)
      : {
          x: cesiumCamera.upWC.x,
          y: cesiumCamera.upWC.y,
          z: cesiumCamera.upWC.z,
        };

    runtime.cameraEntity.setPosition(cameraPosition.x, cameraPosition.y, cameraPosition.z);

    const target = new pc.Vec3(
      cameraPosition.x + cameraDirection.x,
      cameraPosition.y + cameraDirection.y,
      cameraPosition.z + cameraDirection.z
    );
    const up = new pc.Vec3(cameraUp.x, cameraUp.y, cameraUp.z);
    runtime.cameraEntity.lookAt(target, up);

    if (typeof frustum.fovy === 'number') {
      cameraComponent.projection = pc.PROJECTION_PERSPECTIVE;
      cameraComponent.fov = Cesium.Math.toDegrees(frustum.fovy);
      cameraComponent.aspectRatio = runtime.canvas.width / runtime.canvas.height;
      cameraComponent.nearClip = Math.max(0.01, frustum.near || 0.01);
      cameraComponent.farClip = Math.max(cameraComponent.nearClip + 1, frustum.far || 10000000);
    }

    runtime.app.renderNextFrame = true;
  }

  window.gsplatRuntimeAdapter = {
    acquireRuntime,
    releaseRuntime,
    loadGSplat,
    loadGSplatFromBuffer,
    loadGSplatFromUrl,
    createSplatResource,
    destroySplatResource,
    syncCesiumCamera,
  };
})();
