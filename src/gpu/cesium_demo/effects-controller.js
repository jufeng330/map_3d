(function () {
  function supportsStage(factory) {
    return typeof factory === 'function';
  }

  function createCesiumEffectsController(options) {
    const {
      Cesium,
      viewer,
      onObjectPicked,
      setStatus,
    } = options;

    const config = {
      atmosphere: {
        enabled: true,
        highDynamicRange: true,
      },
      clouds: {
        enabled: true,
        brightnessShift: 0.02,
        saturationShift: -0.08,
        coverage: 0.78,
        speed: 1.0,
        opacity: 0.75,
      },
      fog: {
        enabled: true,
        density: 0.0025,
        minimumBrightness: 0.55,
      },
      lighting: {
        enabled: true,
        mode: 'default',
        goldenIntensity: 0.0,
      },
      shadows: {
        enabled: true,
        softShadows: true,
        maximumDistance: 5000,
      },
      water: {
        enabled: false,
        opacity: 0.55,
        waveFrequency: 850.0,
        animationSpeed: 0.015,
        amplitude: 6.0,
      },
      weather: {
        enabled: false,
        mode: 'none',
        intensity: 0.35,
      },
      postProcess: {
        enabled: true,
        brightness: 1.08,
        contrast: 1.18,
      },
      selection: {
        enabled: true,
        color: '#f59e0b',
        length: 1.2,
      },
    };

    const objectEntities = new Map();
    let pickHandler = null;
    let silhouetteStage = null;
    let brightnessContrastStage = null;
    let goldenHourStage = null;
    let weatherStage = null;
    let rainStage = null;
    let snowStage = null;
    let fogStage = null;
    let cloudOverlayStage = null;
    let waterEntity = null;
    let defaultSkyBox = null;
    let updateCounter = 0;

    function notify(message) {
      if (typeof setStatus === 'function') {
        setStatus(message);
      }
    }

    function getVisibleEntitiesForObject(objectId) {
      const entries = objectEntities.get(objectId);
      if (!entries?.size) {
        return [];
      }
      return Array.from(entries).filter((entity) => entity && entity.show !== false);
    }

    function getSkyBoxSources(mode) {
      if (mode === 'golden') {
        return {
          positiveX: '/dev-kit-static/images/SkyBox/SunSetRight.png',
          negativeX: '/dev-kit-static/images/SkyBox/SunSetLeft.png',
          positiveY: '/dev-kit-static/images/SkyBox/SunSetFront.png',
          negativeY: '/dev-kit-static/images/SkyBox/SunSetBack.png',
          positiveZ: '/dev-kit-static/images/SkyBox/SunSetUp.png',
          negativeZ: '/dev-kit-static/images/SkyBox/SunSetDown.png',
        };
      }
      return {
        positiveX: '/dev-kit-static/images/SkyBox/rightav9.jpg',
        negativeX: '/dev-kit-static/images/SkyBox/leftav9.jpg',
        positiveY: '/dev-kit-static/images/SkyBox/frontav9.jpg',
        negativeY: '/dev-kit-static/images/SkyBox/backav9.jpg',
        positiveZ: '/dev-kit-static/images/SkyBox/topav9.jpg',
        negativeZ: '/dev-kit-static/images/SkyBox/bottomav9.jpg',
      };
    }

    function skyboxAssetReachable(sources) {
      const sample = sources?.positiveX;
      if (!sample) {
        return Promise.resolve(false);
      }
      return fetch(sample, { method: 'HEAD', cache: 'no-store' })
        .then((response) => response.ok)
        .catch(() => false);
    }

    function ensureRainStage() {
      if (rainStage || !viewer.scene?.postProcessStages) {
        return rainStage;
      }
      const fragmentShader = 'uniform sampler2D colorTexture;\n\
in vec2 v_textureCoordinates;\n\
float hash(float x){\n\
return fract(sin(x*23.3)*13.13);\n\
}\n\
void main(){\n\
float time = czm_frameNumber / 60.0;\n\
vec2 resolution = czm_viewport.zw;\n\
vec2 uv=(gl_FragCoord.xy*2.-resolution.xy)/min(resolution.x,resolution.y);\n\
vec3 c=vec3(.6,.7,.8);\n\
float a=-.4;\n\
float si=sin(a),co=cos(a);\n\
uv*=mat2(co,-si,si,co);\n\
uv*=length(uv+vec2(0,4.9))*.3+1.;\n\
float v=1.-sin(hash(floor(uv.x*100.))*2.);\n\
float b=clamp(abs(sin(20.*time*v+uv.y*(5./(2.+v))))-.95,0.,1.)*20.;\n\
c*=v*b;\n\
out_FragColor = mix(texture(colorTexture, v_textureCoordinates), vec4(c, 1), 0.3);\n\
}';
      rainStage = new Cesium.PostProcessStage({
        name: 'devkit-rain-stage',
        fragmentShader,
      });
      rainStage.enabled = false;
      viewer.scene.postProcessStages.add(rainStage);
      return rainStage;
    }

    function ensureCloudOverlayStage() {
      if (cloudOverlayStage || !viewer.scene?.postProcessStages) {
        return cloudOverlayStage;
      }
      const fragmentShader = `
        uniform sampler2D colorTexture;
        uniform float time;
        uniform float intensity;
        uniform float coverage;
        uniform float speed;
        uniform float opacity;
        in vec2 v_textureCoordinates;

        float hash(vec2 p){
          return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
        }

        float noise(vec2 p){
          vec2 i = floor(p);
          vec2 f = fract(p);
          vec2 u = f * f * (3.0 - 2.0 * f);
          float a = hash(i);
          float b = hash(i + vec2(1.0, 0.0));
          float c = hash(i + vec2(0.0, 1.0));
          float d = hash(i + vec2(1.0, 1.0));
          return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
        }

        float fbm(vec2 p){
          float v = 0.0;
          float a = 0.5;
          for (int i = 0; i < 5; i++) {
            v += a * noise(p);
            p = p * 2.0 + vec2(10.0, 8.0);
            a *= 0.5;
          }
          return v;
        }

        void main(){
          vec2 uv = v_textureCoordinates;
          vec4 base = texture(colorTexture, uv);
          vec2 p1 = vec2(uv.x * 2.2 + time * 0.008 * speed, uv.y * 1.4 - time * 0.0016 * speed);
          vec2 p2 = vec2(uv.x * 3.9 - time * 0.005 * speed, uv.y * 2.7 + time * 0.0012 * speed);
          float c1 = fbm(p1);
          float c2 = fbm(p2);
          float cloud = smoothstep(coverage - 0.22, coverage + 0.12, mix(c1, c2, 0.42));
          float mask = smoothstep(0.02, 0.95, uv.y);
          float alpha = cloud * mask * intensity;
          vec3 cloudCol = vec3(0.9, 0.93, 0.97);
          vec3 col = mix(base.rgb, cloudCol, alpha * opacity);
          col = mix(col, vec3(dot(col, vec3(0.299, 0.587, 0.114))), alpha * 0.12);
          out_FragColor = vec4(clamp(col, 0.0, 1.0), base.a);
        }
      `;
      cloudOverlayStage = new Cesium.PostProcessStage({
        name: 'devkit-cloud-overlay-stage',
        fragmentShader,
        uniforms: {
          time: () => (Date.now() % 1000000) / 1000,
          intensity: () => (config.clouds.enabled ? 0.9 : 0.0),
          coverage: () => Number(config.clouds.coverage) || 0.78,
          speed: () => Number(config.clouds.speed) || 1.0,
          opacity: () => Number(config.clouds.opacity) || 0.75,
        },
      });
      cloudOverlayStage.enabled = false;
      viewer.scene.postProcessStages.add(cloudOverlayStage);
      return cloudOverlayStage;
    }

    function ensureSnowStage() {
      if (snowStage || !viewer.scene?.postProcessStages) {
        return snowStage;
      }
      const fragmentShader = 'uniform sampler2D colorTexture;\n\
in vec2 v_textureCoordinates;\n\
float snow(vec2 uv,float scale){\n\
float time = czm_frameNumber / 60.0;\n\
float w=smoothstep(1.,0.,-uv.y*(scale/10.));\n\
if(w<.1)return 0.;\n\
uv+=time/scale;\n\
uv.y+=time*2./scale;\n\
uv.x+=sin(uv.y+time*.5)/scale;\n\
uv*=scale;\n\
vec2 s=floor(uv),f=fract(uv),p;\n\
float k=3.,d;\n\
p=.5+.35*sin(11.*fract(sin((s+p+scale)*mat2(7,3,6,5))*5.))-f;\n\
d=length(p);\n\
k=min(d,k);\n\
k=smoothstep(0.,k,sin(f.x+f.y)*0.01);\n\
return k*w;\n\
}\n\
void main(){\n\
vec2 resolution = czm_viewport.zw;\n\
vec2 uv=(gl_FragCoord.xy*2.-resolution.xy)/min(resolution.x,resolution.y);\n\
float c = 0.0;\n\
c+=snow(uv,10.);\n\
c+=snow(uv,8.);\n\
c+=snow(uv,6.);\n\
c+=snow(uv,5.);\n\
vec3 finalColor=vec3(c);\n\
out_FragColor = mix(texture(colorTexture, v_textureCoordinates), vec4(finalColor,1), 0.35);\n\
}';
      snowStage = new Cesium.PostProcessStage({
        name: 'devkit-snow-stage',
        fragmentShader,
      });
      snowStage.enabled = false;
      viewer.scene.postProcessStages.add(snowStage);
      return snowStage;
    }

    function ensureFogStage() {
      if (fogStage || !viewer.scene?.postProcessStages) {
        return fogStage;
      }
      const fragmentShader = 'float getDistance(sampler2D depthTexture, vec2 texCoords){\n\
float depth = czm_unpackDepth(texture(depthTexture, texCoords));\n\
if (depth == 0.0) { return czm_infinity; }\n\
vec4 eyeCoordinate = czm_windowToEyeCoordinates(gl_FragCoord.xy, depth);\n\
return -eyeCoordinate.z / eyeCoordinate.w;\n\
}\n\
float interpolateByDistance(vec4 nearFarScalar, float distance){\n\
float startDistance = nearFarScalar.x;\n\
float startValue = nearFarScalar.y;\n\
float endDistance = nearFarScalar.z;\n\
float endValue = nearFarScalar.w;\n\
float t = clamp((distance - startDistance) / (endDistance - startDistance), 0.0, 1.0);\n\
return mix(startValue, endValue, t);\n\
}\n\
vec4 alphaBlend(vec4 sourceColor, vec4 destinationColor){\n\
return sourceColor * vec4(sourceColor.aaa, 1.0) + destinationColor * (1.0 - sourceColor.a);\n\
}\n\
uniform sampler2D colorTexture;\n\
uniform sampler2D depthTexture;\n\
uniform vec4 fogByDistance;\n\
uniform vec4 fogColor;\n\
in vec2 v_textureCoordinates;\n\
void main(void){\n\
float distance = getDistance(depthTexture, v_textureCoordinates);\n\
vec4 sceneColor = texture(colorTexture, v_textureCoordinates);\n\
float blendAmount = interpolateByDistance(fogByDistance, distance);\n\
vec4 finalFogColor = vec4(fogColor.rgb, fogColor.a * blendAmount);\n\
out_FragColor = alphaBlend(finalFogColor, sceneColor);\n\
}';
      fogStage = new Cesium.PostProcessStage({
        name: 'devkit-fog-stage',
        fragmentShader,
        uniforms: {
          fogByDistance: new Cesium.Cartesian4(10, 0.0, 220, 0.45),
          fogColor: Cesium.Color.fromCssColorString('#dbe8f2'),
        },
      });
      fogStage.enabled = false;
      viewer.scene.postProcessStages.add(fogStage);
      return fogStage;
    }

    function applyAtmosphere() {
      if (!viewer.scene) {
        return;
      }
      viewer.scene.skyAtmosphere.show = !!config.atmosphere.enabled;
      viewer.scene.highDynamicRange = !!config.atmosphere.highDynamicRange;
      if (viewer.scene.globe) {
        viewer.scene.globe.showGroundAtmosphere = !!config.atmosphere.enabled;
        viewer.scene.globe.atmosphereLightIntensity = config.atmosphere.enabled ? 10.0 : 0.0;
      }
    }

    async function applyClouds() {
      if (!viewer.scene?.skyAtmosphere) {
        return;
      }
      const enabled = !!config.clouds.enabled;
      console.info('[effects:clouds]', 'apply start', { enabled });
      viewer.scene.skyAtmosphere.show = !!config.atmosphere.enabled || enabled;
      if (viewer.scene.skyAtmosphere.atmosphereHueShift !== undefined) {
        viewer.scene.skyAtmosphere.atmosphereHueShift = enabled ? -0.03 : 0.0;
      }
      if (viewer.scene.skyAtmosphere.atmosphereSaturationShift !== undefined) {
        viewer.scene.skyAtmosphere.atmosphereSaturationShift = enabled ? Number(config.clouds.saturationShift) || -0.08 : 0.0;
      }
      if (viewer.scene.skyAtmosphere.atmosphereBrightnessShift !== undefined) {
        viewer.scene.skyAtmosphere.atmosphereBrightnessShift = enabled ? Number(config.clouds.brightnessShift) || 0.02 : 0.0;
      }
      if (!defaultSkyBox) {
        defaultSkyBox = viewer.scene.skyBox;
      }
      if (enabled) {
        if (config.lighting?.mode === 'golden') {
          const goldenSources = getSkyBoxSources('golden');
          const reachable = await skyboxAssetReachable(goldenSources);
          if (reachable) {
            viewer.scene.skyBox = new Cesium.SkyBox({ sources: goldenSources });
            console.info('[effects:clouds]', 'using golden skybox', goldenSources);
          } else if (defaultSkyBox) {
            viewer.scene.skyBox = defaultSkyBox;
            console.warn('[effects:clouds]', 'golden skybox unreachable, fallback default');
          }
        } else if (defaultSkyBox) {
          viewer.scene.skyBox = defaultSkyBox;
          console.info('[effects:clouds]', 'cloudy mode keeps default skybox; overlay drives cloud effect');
        }
      } else if (defaultSkyBox) {
        viewer.scene.skyBox = defaultSkyBox;
        console.info('[effects:clouds]', 'restore default cesium skybox');
      }
      const overlay = ensureCloudOverlayStage();
      if (overlay) {
        overlay.enabled = enabled;
        console.info('[effects:cloud-overlay]', 'state', {
          enabled,
          intensity: enabled ? 0.9 : 0.0,
          coverage: config.clouds.coverage,
          speed: config.clouds.speed,
          opacity: config.clouds.opacity,
        });
      }
    }

    function applyFog() {
      if (!viewer.scene?.fog) {
        return;
      }
      viewer.scene.fog.enabled = !!config.fog.enabled;
      viewer.scene.fog.density = Number(config.fog.density) || 0.0009;
      viewer.scene.fog.minimumBrightness = Number(config.fog.minimumBrightness) || 0.35;
    }

    function applyLighting() {
      if (viewer.scene?.globe) {
        viewer.scene.globe.enableLighting = !!config.lighting.enabled;
      }
    }

    function ensureGoldenHourStage() {
      if (goldenHourStage || !viewer.scene?.postProcessStages) {
        return goldenHourStage;
      }
      const fragmentShader = `
        uniform sampler2D colorTexture;
        uniform float intensity;
        in vec2 v_textureCoordinates;
        void main() {
          vec4 base = texture(colorTexture, v_textureCoordinates);
          vec3 warm = vec3(1.04, 0.98, 0.92);
          vec3 cooled = mix(base.rgb, base.rgb * warm, intensity);
          float vignette = smoothstep(1.2, 0.25, distance(v_textureCoordinates, vec2(0.5)));
          vec3 outColor = mix(base.rgb, cooled, intensity * (0.45 + 0.25 * vignette));
          out_FragColor = vec4(clamp(outColor, 0.0, 1.0), base.a);
        }
      `;
      goldenHourStage = new Cesium.PostProcessStage({
        name: 'golden-hour-stage',
        fragmentShader,
        uniforms: {
          intensity: () => Number(config.lighting.goldenIntensity) || 0.0,
        },
      });
      goldenHourStage.enabled = false;
      viewer.scene.postProcessStages.add(goldenHourStage);
      return goldenHourStage;
    }

    function applyShadows() {
      viewer.shadows = !!config.shadows.enabled;
      if (viewer.scene?.globe && Cesium.ShadowMode) {
        viewer.scene.globe.shadows = config.shadows.enabled ? Cesium.ShadowMode.ENABLED : Cesium.ShadowMode.DISABLED;
      }
      if ('terrainShadows' in viewer && Cesium.ShadowMode) {
        viewer.terrainShadows = config.shadows.enabled ? Cesium.ShadowMode.ENABLED : Cesium.ShadowMode.DISABLED;
      }
      if (viewer.shadowMap) {
        if ('softShadows' in viewer.shadowMap) {
          viewer.shadowMap.softShadows = !!config.shadows.softShadows;
        }
        if ('maximumDistance' in viewer.shadowMap) {
          viewer.shadowMap.maximumDistance = Number(config.shadows.maximumDistance) || 5000;
        }
      }
    }

    function getWaterCenter() {
      const camera = viewer.scene?.camera;
      if (camera?.positionCartographic) {
        return {
          lon: Cesium.Math.toDegrees(camera.positionCartographic.longitude),
          lat: Cesium.Math.toDegrees(camera.positionCartographic.latitude),
        };
      }
      return { lon: 0, lat: 0 };
    }

    function ensureWaterEntity() {
      if (waterEntity) {
        return waterEntity;
      }
      const center = getWaterCenter();
      waterEntity = viewer.entities.add({
        id: 'demo-water-area',
        position: Cesium.Cartesian3.fromDegrees(center.lon, center.lat, 0),
        ellipse: {
          semiMajorAxis: 260,
          semiMinorAxis: 190,
          material: Cesium.Material.fromType('Water', {
            baseWaterColor: Cesium.Color.fromCssColorString('#2f8fca').withAlpha(0.6),
            blendColor: Cesium.Color.fromCssColorString('#6db4de').withAlpha(0.35),
            frequency: Number(config.water.waveFrequency) || 850.0,
            animationSpeed: Number(config.water.animationSpeed) || 0.015,
            amplitude: Number(config.water.amplitude) || 6.0,
            specularIntensity: 0.6,
          }),
          height: 0,
        },
        show: false,
      });
      return waterEntity;
    }

    function applyWater() {
      const entity = ensureWaterEntity();
      entity.show = !!config.water.enabled;
      if (!entity.ellipse) {
        return;
      }
      entity.ellipse.material = Cesium.Material.fromType('Water', {
        baseWaterColor: Cesium.Color.fromCssColorString('#2f8fca').withAlpha(Number(config.water.opacity) || 0.55),
        blendColor: Cesium.Color.fromCssColorString('#6db4de').withAlpha(0.35),
        frequency: Number(config.water.waveFrequency) || 850.0,
        animationSpeed: Number(config.water.animationSpeed) || 0.015,
        amplitude: Number(config.water.amplitude) || 6.0,
        specularIntensity: 0.6,
      });
    }

    function ensureWeatherStage() {
      if (weatherStage || !viewer.scene?.postProcessStages) {
        return weatherStage;
      }
      const fragmentShader = `
        uniform sampler2D colorTexture;
        uniform float intensity;
        uniform float time;
        uniform int mode;
        in vec2 v_textureCoordinates;

        float hash(vec2 p) {
          return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
        }

        float noise(vec2 p) {
          vec2 i = floor(p);
          vec2 f = fract(p);
          vec2 u = f * f * (3.0 - 2.0 * f);
          float a = hash(i);
          float b = hash(i + vec2(1.0, 0.0));
          float c = hash(i + vec2(0.0, 1.0));
          float d = hash(i + vec2(1.0, 1.0));
          return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
        }

        void main() {
          vec2 uv = v_textureCoordinates;
          vec4 color = texture(colorTexture, uv);
          float rain = 0.0;
          float snow = 0.0;
          float haze = 0.0;

          if (mode == 1) {
            vec2 rainUv = vec2(uv.x * 170.0 + uv.y * 22.0 + time * 2.2, uv.y * 120.0 - time * 6.0);
            float streak = smoothstep(0.86, 1.0, noise(rainUv));
            float streak2 = smoothstep(0.90, 1.0, noise(rainUv * 1.6 + 21.0));
            rain = (streak * 0.65 + streak2 * 0.35) * intensity;
            haze = smoothstep(0.0, 0.85, uv.y) * intensity * 0.28;
          } else if (mode == 2) {
            vec2 snowUv = vec2(uv.x * 95.0 + sin(time * 0.55 + uv.y * 8.0) * 0.8, uv.y * 95.0 - time * 1.6);
            float flakes = smoothstep(0.94, 1.0, noise(snowUv));
            float flakes2 = smoothstep(0.965, 1.0, noise(snowUv * 1.8 + 9.0));
            snow = (flakes * 0.65 + flakes2 * 0.35) * intensity;
            haze = smoothstep(0.15, 1.0, uv.y) * intensity * 0.22;
          } else if (mode == 3) {
            float low = smoothstep(0.0, 0.7, uv.y);
            float high = smoothstep(0.45, 1.0, uv.y) * 0.4;
            haze = (low + high) * intensity * 0.6;
          }

          vec3 mixedColor = color.rgb;
          mixedColor = mix(mixedColor, vec3(0.76, 0.81, 0.88), haze * 0.75);
          mixedColor += vec3(0.70, 0.78, 0.88) * rain * 0.30;
          mixedColor += vec3(1.0) * snow * 0.50;
          float desat = clamp(haze * 0.55 + rain * 0.15, 0.0, 0.75);
          float gray = dot(mixedColor, vec3(0.299, 0.587, 0.114));
          mixedColor = mix(mixedColor, vec3(gray), desat);
          out_FragColor = vec4(clamp(mixedColor, 0.0, 1.0), color.a);
        }
      `;
      weatherStage = new Cesium.PostProcessStage({
        name: 'demo-weather-stage',
        fragmentShader,
        uniforms: {
          intensity: () => Number(config.weather.intensity) || 0.35,
          time: () => (Date.now() % 1000000) / 1000,
          mode: () => {
            if (!config.weather.enabled) {
              return 0;
            }
            if (config.weather.mode === 'rain') {
              return 1;
            }
            if (config.weather.mode === 'snow') {
              return 2;
            }
            if (config.weather.mode === 'haze') {
              return 3;
            }
            return 0;
          },
        },
      });
      weatherStage.enabled = false;
      viewer.scene.postProcessStages.add(weatherStage);
      return weatherStage;
    }

    function applyWeather() {
      ensureRainStage();
      ensureSnowStage();
      ensureFogStage();
      if (rainStage) {
        rainStage.enabled = !!config.weather.enabled && config.weather.mode === 'rain';
      }
      if (snowStage) {
        snowStage.enabled = !!config.weather.enabled && config.weather.mode === 'snow';
      }
      if (fogStage) {
        fogStage.enabled = !!config.weather.enabled && (config.weather.mode === 'haze' || config.weather.mode === 'rain' || config.weather.mode === 'snow');
      }
      if (config.weather.enabled && (config.weather.mode === 'haze' || config.weather.mode === 'rain' || config.weather.mode === 'snow')) {
        config.fog.enabled = true;
        config.fog.density = Math.max(Number(config.fog.density) || 0.0025, 0.0042);
      }
    }

    function ensureSilhouetteStage() {
      if (silhouetteStage || !viewer.scene?.postProcessStages) {
        return silhouetteStage;
      }
      if (!supportsStage(Cesium.PostProcessStageLibrary?.createSilhouetteStage)) {
        return null;
      }
      silhouetteStage = Cesium.PostProcessStageLibrary.createSilhouetteStage();
      silhouetteStage.enabled = !!config.selection.enabled;
      silhouetteStage.uniforms.color = Cesium.Color.fromCssColorString(config.selection.color);
      silhouetteStage.uniforms.length = Number(config.selection.length) || 0.35;
      silhouetteStage.selected = [];
      viewer.scene.postProcessStages.add(silhouetteStage);
      return silhouetteStage;
    }

    function ensureBrightnessContrastStage() {
      if (brightnessContrastStage || !viewer.scene?.postProcessStages) {
        return brightnessContrastStage;
      }
      if (!supportsStage(Cesium.PostProcessStageLibrary?.createBrightnessStage)) {
        return null;
      }
      brightnessContrastStage = Cesium.PostProcessStageLibrary.createBrightnessStage();
      brightnessContrastStage.enabled = !!config.postProcess.enabled;
      if (brightnessContrastStage.uniforms) {
        if ('brightness' in brightnessContrastStage.uniforms) {
          brightnessContrastStage.uniforms.brightness = Number(config.postProcess.brightness) || 1.02;
        }
        if ('contrast' in brightnessContrastStage.uniforms) {
          brightnessContrastStage.uniforms.contrast = Number(config.postProcess.contrast) || 1.08;
        }
      }
      viewer.scene.postProcessStages.add(brightnessContrastStage);
      return brightnessContrastStage;
    }

    function applyPostProcess() {
      const stage = ensureBrightnessContrastStage();
      if (!stage) {
        return;
      }
      stage.enabled = !!config.postProcess.enabled;
      if (stage.uniforms) {
        if ('brightness' in stage.uniforms) {
          stage.uniforms.brightness = Number(config.postProcess.brightness) || 1.02;
        }
        if ('contrast' in stage.uniforms) {
          stage.uniforms.contrast = Number(config.postProcess.contrast) || 1.08;
        }
      }

      const goldenStage = ensureGoldenHourStage();
      if (goldenStage) {
        goldenStage.enabled = config.lighting.mode === 'golden' && Number(config.lighting.goldenIntensity) > 0;
      }
    }

    function applySelectionStyle() {
      const stage = ensureSilhouetteStage();
      if (!stage) {
        return;
      }
      stage.enabled = !!config.selection.enabled;
      stage.uniforms.color = Cesium.Color.fromCssColorString(config.selection.color);
      stage.uniforms.length = Number(config.selection.length) || 0.35;
    }

    async function applyDefaults(source) {
      applyAtmosphere();
      await applyClouds();
      applyFog();
      applyLighting();
      applyShadows();
      applyWater();
      applyWeather();
      applyPostProcess();
      applySelectionStyle();
      console.info('[effects:update]', 'apply done', {
        source,
        cloudsEnabled: !!config.clouds.enabled,
        weatherEnabled: !!config.weather.enabled,
        weatherMode: config.weather.mode,
        fogEnabled: !!config.fog.enabled,
        fogDensity: config.fog.density,
      });
      notify('已应用环境特效：天空/大气、雾、光照阴影、水面、天气与后处理。');
    }

    async function updateSceneEffects(partialConfig, meta) {
      if (!partialConfig || typeof partialConfig !== 'object') {
        return;
      }
      const source = meta?.source || 'unknown';
      updateCounter += 1;
      const updateId = updateCounter;
      console.info('[effects:update]', 'start', {
        updateId,
        source,
        patchKeys: Object.keys(partialConfig),
      });
      for (const [key, value] of Object.entries(partialConfig)) {
        if (!config[key] || typeof value !== 'object' || !value) {
          continue;
        }
        Object.assign(config[key], value);
      }
      console.info('[effects:update]', 'merged', {
        updateId,
        source,
        cloudsEnabled: !!config.clouds.enabled,
        weatherEnabled: !!config.weather.enabled,
        weatherMode: config.weather.mode,
      });
      await applyDefaults(source);
    }

    function registerObjectEntities(objectId, entities) {
      if (!objectId) {
        return;
      }
      const list = Array.isArray(entities) ? entities : [entities];
      let bucket = objectEntities.get(objectId);
      if (!bucket) {
        bucket = new Set();
        objectEntities.set(objectId, bucket);
      }
      for (const entity of list) {
        if (!entity) {
          continue;
        }
        entity._demoObjectId = objectId;
        bucket.add(entity);
      }
    }

    function unregisterAllObjectEntities() {
      objectEntities.clear();
      clearSelection();
    }

    function setSelectedObject(objectId) {
      const stage = ensureSilhouetteStage();
      if (!stage) {
        return;
      }
      if (!objectId) {
        stage.selected = [];
        return;
      }
      stage.selected = getVisibleEntitiesForObject(objectId);
    }

    function clearSelection() {
      const stage = ensureSilhouetteStage();
      if (!stage) {
        return;
      }
      stage.selected = [];
    }

    function bindDefaultPicking() {
      if (pickHandler || !viewer.scene?.canvas || typeof onObjectPicked !== 'function') {
        return;
      }
      pickHandler = new Cesium.ScreenSpaceEventHandler(viewer.scene.canvas);
      pickHandler.setInputAction((movement) => {
        const picked = viewer.scene.pick(movement.position);
        const objectId = picked?.id?._demoObjectId;
        if (objectId) {
          onObjectPicked(objectId, 'scene-pick');
        }
      }, Cesium.ScreenSpaceEventType.LEFT_CLICK);
    }

    function getConfig() {
      return JSON.parse(JSON.stringify(config));
    }

    function destroy() {
      clearSelection();
      unregisterAllObjectEntities();
      if (pickHandler) {
        pickHandler.destroy();
        pickHandler = null;
      }
      if (viewer.scene?.postProcessStages) {
        if (silhouetteStage) {
          viewer.scene.postProcessStages.remove(silhouetteStage);
          silhouetteStage = null;
        }
        if (brightnessContrastStage) {
          viewer.scene.postProcessStages.remove(brightnessContrastStage);
          brightnessContrastStage = null;
        }
        if (goldenHourStage) {
          viewer.scene.postProcessStages.remove(goldenHourStage);
          goldenHourStage = null;
        }
        if (weatherStage) {
          viewer.scene.postProcessStages.remove(weatherStage);
          weatherStage = null;
        }
        if (rainStage) {
          viewer.scene.postProcessStages.remove(rainStage);
          rainStage = null;
        }
        if (snowStage) {
          viewer.scene.postProcessStages.remove(snowStage);
          snowStage = null;
        }
        if (fogStage) {
          viewer.scene.postProcessStages.remove(fogStage);
          fogStage = null;
        }
        if (cloudOverlayStage) {
          viewer.scene.postProcessStages.remove(cloudOverlayStage);
          cloudOverlayStage = null;
        }
      }
      if (waterEntity) {
        viewer.entities.remove(waterEntity);
        waterEntity = null;
      }
    }

    return {
      applyDefaults,
      updateSceneEffects,
      setSelectedObject,
      clearSelection,
      registerObjectEntities,
      unregisterAllObjectEntities,
      bindDefaultPicking,
      destroy,
      getConfig,
    };
  }

  window.createCesiumEffectsController = createCesiumEffectsController;
})();
