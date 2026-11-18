#include "AtmosphereRef.h"

#include <cmath>

// Based on: https://github.com/sebh/UnrealEngineSkyAtmosphere

namespace Ray {
#include "precomputed/__3d_noise_tex.inl"
#include "precomputed/__cirrus_tex.inl"
#include "precomputed/__curl_tex.inl"
#include "precomputed/__moon_tex.inl"
#include "precomputed/__weather_tex.inl"

force_inline float remap(const float value, const float original_min) {
    return saturate((value - original_min) / (1.000001f - original_min));
}

// GPU PRO 7 - Real-time Volumetric Cloudscapes
// https://www.guerrilla-games.com/read/the-real-time-volumetric-cloudscapes-of-horizon-zero-dawn
// https://github.com/sebh/TileableVolumeNoise
force_inline float remap(float value, float original_min, float original_max, float new_min, float new_max) {
    return new_min +
           (saturate((value - original_min) / (0.0000001f + original_max - original_min)) * (new_max - new_min));
}

namespace Ref {
float fast_exp(float x) {
    union {
        float f;
        int32_t i;
    } reinterpreter;
    reinterpreter.i = (int32_t)(12102203.0f * x) + 127 * (1 << 23);
    int32_t m = (reinterpreter.i >> 7) & 0xFFFF; // copy mantissa
    // empirical values for small maximum relative error (1.21e-5):
    reinterpreter.i += (((((((((((3537 * m) >> 16) + 13668) * m) >> 18) + 15817) * m) >> 14) - 80470) * m) >> 11);
    return reinterpreter.f;
}

fvec4 fast_exp(fvec4 x) {
    x.set<3>(0.0f);
    ivec4 i = ivec4(12102203.0f * x) + 127 * (1 << 23);
    const ivec4 m = (i >> 7) & 0xFFFF; // copy mantissa
    i += srai((srai((srai((srai(3537 * m, 16) + 13668) * m, 18) + 15817) * m, 14) - 80470) * m, 11);
    return simd_cast(i);
}

// Math
fvec2 SphereIntersection(fvec4 ray_start, const fvec4 &ray_dir, const fvec4 &sphere_center, const float sphere_radius) {
    ray_start -= sphere_center;
    const float a = dot(ray_dir, ray_dir);
    const float b = 2.0f * dot(ray_start, ray_dir);
    const float c = dot(ray_start, ray_start) - (sphere_radius * sphere_radius);
    float d = b * b - 4 * a * c;
    if (d < 0) {
        return fvec2{-1};
    } else {
        d = sqrtf(d);
        return fvec2{-b - d, -b + d} / (2 * a);
    }
}

fvec2 PlanetIntersection(const atmosphere_params_t &params, const fvec4 &ray_start, const fvec4 &ray_dir) {
    const fvec4 planet_center = fvec4(0, -params.planet_radius, 0, 0);
    return SphereIntersection(ray_start, ray_dir, planet_center, params.planet_radius);
}

fvec2 AtmosphereIntersection(const atmosphere_params_t &params, const fvec4 &ray_start, const fvec4 &ray_dir) {
    const fvec4 planet_center = fvec4(0, -params.planet_radius, 0, 0);
    return SphereIntersection(ray_start, ray_dir, planet_center, params.planet_radius + params.atmosphere_height);
}

fvec4 CloudsIntersection(const atmosphere_params_t &params, const fvec4 &ray_start, const fvec4 &ray_dir) {
    const fvec4 planet_center = fvec4(0, -params.planet_radius, 0, 0);
    const fvec2 beg =
        SphereIntersection(ray_start, ray_dir, planet_center, params.planet_radius + params.clouds_height_beg);
    const fvec2 end =
        SphereIntersection(ray_start, ray_dir, planet_center, params.planet_radius + params.clouds_height_end);
    return {beg.get<0>(), beg.get<1>(), end.get<0>(), end.get<1>()};
}

fvec2 MoonIntersection(const atmosphere_params_t &params, const fvec4 &ray_start, const fvec4 &ray_dir) {
    const fvec4 planet_center = fvec4{params.moon_dir, vector_aligned} * params.moon_distance;
    return SphereIntersection(ray_start, ray_dir, planet_center, params.moon_radius);
}

// Lambert moon lit by the sun; normalized so a full moon overhead yields albedo * sun_irradiance * 2*r^2/(3*d^2)
fvec4 MoonIrradiance(const atmosphere_params_t &params, const fvec4 &light_dir, const fvec4 &moon_dir,
                     const fvec4 &sun_irradiance) {
    if (params.moon_radius <= 0.0f) {
        return fvec4{0.0f};
    }

    // Phase angle: angle at the moon between the directions to the sun and to earth
    const float cos_alpha = clamp(-dot(light_dir, moon_dir), -1.0f, 1.0f);
    const float alpha = portable_acosf(cos_alpha);

    // Lambert sphere phase law, normalized to 1.0 at full moon
    const float lunar_phase = (portable_sin(alpha) + (PI - alpha) * cos_alpha) / PI;

    const float r = params.moon_radius / params.moon_distance;
    const float scale = (2.0f / 3.0f) * r * r * lunar_phase;

    return sun_irradiance * fvec4{params.moon_albedo, vector_aligned} * scale;
}

namespace {

constexpr int GL_N = 16;
constexpr float gl_nodes[GL_N] = {
    -0.9894009349916499f, -0.9445750230732326f, -0.8656312023878318f, -0.7554044083550030f,
    -0.6178762444026438f, -0.4580167776572274f, -0.2816035507792589f, -0.0950125098376374f,
    0.0950125098376374f,  0.2816035507792589f,  0.4580167776572274f,  0.6178762444026438f,
    0.7554044083550030f,  0.8656312023878318f,  0.9445750230732326f,  0.9894009349916499f};
constexpr float gl_weights[GL_N] = {0.0271524594117541f, 0.0622535239386478f, 0.0951585116824929f, 0.1246289712555339f,
                                    0.1495959888165768f, 0.1691565193950026f, 0.1826034150449236f, 0.1894506104550685f,
                                    0.1894506104550685f, 0.1826034150449236f, 0.1691565193950026f, 0.1495959888165768f,
                                    0.1246289712555339f, 0.0951585116824929f, 0.0622535239386478f, 0.0271524594117541f};

struct cap_cell_span {
    float phi, w_phi, theta_lo, theta_hi;
};

// Bounding-sphere quick test: -1 = cell entirely outside the cap, 1 = entirely inside, 0 = undecided
int CapCellQuickTest(const fvec4 &cap_dir, const float rho, const float theta0, const float theta1, const float phi0,
                     const float phi1) {
    const float th_mid = 0.5f * (theta0 + theta1), ph_mid = 0.5f * (phi0 + phi1);
    const fvec2 sc_m = portable_sincos(th_mid), sp_m = portable_sincos(ph_mid);
    const fvec4 cell_dir{sc_m.get<0>() * sp_m.get<1>(), sc_m.get<1>(), sc_m.get<0>() * sp_m.get<0>(), 0.0f};
    const float h_t = 0.5f * (theta1 - theta0), h_p = 0.5f * (phi1 - phi0);
    const float dist = portable_acosf(clamp(dot(cell_dir, cap_dir), -1.0f, 1.0f));
    if (dist > rho + sqrtf(h_t * h_t + h_p * h_p)) {
        return -1;
    }
    return dist + sqrtf(h_t * h_t + h_p * h_p) < rho ? 1 : 0;
}

// Along each GL8 meridian the cap spans [psi - alpha, psi + alpha] (spherical law of cosines), clipped to the cell;
// w_phi folds in the GL weight and the ph_half Jacobian
int CollectCapCellSpans(const fvec4 &cap_dir, const float rho, const float theta0, const float theta1, const float phi0,
                        const float phi1, cap_cell_span spans[GL_N]) {
    const float theta_c = portable_acosf(clamp(cap_dir.get<1>(), -1.0f, 1.0f)), phi_c = [&] {
        float p = portable_atan2f(cap_dir.get<2>(), cap_dir.get<0>());
        if (p < 0.0f) {
            p += 2.0f * PI;
        }
        return p;
    }();

    const float cos_rho = portable_cos(rho), ct = portable_cos(theta_c), st = portable_sin(theta_c);
    const float ph_mid = 0.5f * (phi0 + phi1), ph_half = 0.5f * (phi1 - phi0);
    int count = 0;
    for (int i = 0; i < GL_N; ++i) {
        const float phi = ph_mid + ph_half * gl_nodes[i];
        const float bb = st * portable_cos(phi - phi_c);
        const float rr = sqrtf(ct * ct + bb * bb);
        if (rr < cos_rho) {
            continue;
        }
        const float psi = portable_atan2f(bb, ct);
        const float alpha = portable_acosf(fminf(1.0f, cos_rho / rr));
        const float lo = fmaxf(theta0, psi - alpha), hi = fminf(theta1, psi + alpha);
        if (hi > lo) {
            spans[count++] = {phi, gl_weights[i] * ph_half, lo, hi};
        }
    }
    return count;
}

// True when the cap overlaps the cell at all (exact span test only in the undecided quick-test band)
bool CapCellIntersects(const fvec4 &cap_dir, const float rho, const float theta0, const float theta1, const float phi0,
                       const float phi1) {
    const int quick = CapCellQuickTest(cap_dir, rho, theta0, theta1, phi0, phi1);
    if (quick != 0) {
        return quick > 0;
    }
    cap_cell_span spans[GL_N];
    return CollectCapCellSpans(cap_dir, rho, theta0, theta1, phi0, phi1, spans) > 0;
}

} // namespace

// Fraction of the lat-long cell [theta0,theta1]x[phi0,phi1] covered by a cap of angular radius rho around cap_dir
float SphericalCapCellCoverage(const fvec4 &cap_dir, const float rho, const float theta0, const float theta1,
                               const float phi0, const float phi1) {
    if (rho <= 0.0f) {
        return 0.0f;
    }

    const int quick = CapCellQuickTest(cap_dir, rho, theta0, theta1, phi0, phi1);
    if (quick < 0) {
        return 0.0f;
    }
    if (quick > 0) {
        return 1.0f;
    }

    cap_cell_span spans[GL_N];
    const int span_count = CollectCapCellSpans(cap_dir, rho, theta0, theta1, phi0, phi1, spans);
    float area = 0.0f;
    for (int i = 0; i < span_count; ++i) {
        area += spans[i].w_phi * (portable_cos(spans[i].theta_lo) - portable_cos(spans[i].theta_hi));
    }

    const float omega_cell = (portable_cos(theta0) - portable_cos(theta1)) * (phi1 - phi0);
    return clamp(area / omega_cell, 0.0f, 1.0f);
}

// Phase functions
float PhaseRayleigh(const float costh) { return 3 * (1 + costh * costh) / (16 * PI); }
float PhaseMie(const float costh, float g = 0.85f) {
    g = fminf(g, 0.9381f);
    float k = 1.55f * g - 0.55f * g * g * g;
    float kcosth = k * costh;
    return (1 - k * k) / ((4 * PI) * (1 - kcosth) * (1 - kcosth));
}

const float WrenningePhaseScale = 0.9f;
const fvec2 WrenningePhaseParameters = fvec2(-0.2f, 0.8f);

force_inline float HenyeyGreenstein(const float mu, const float inG) {
    return (1.0f - inG * inG) / (powf(1.0f + inG * inG - 2.0f * inG * mu, 1.5f) * 4.0f * PI);
}

force_inline float CloudPhaseFunction(const float mu) {
    return Ray::mix(HenyeyGreenstein(mu, WrenningePhaseParameters.get<0>()),
                    HenyeyGreenstein(mu, WrenningePhaseParameters.get<1>()), 0.7f);
}

fvec4 PhaseWrenninge(float mu) {
    fvec4 phase = 0.0f;
    // Wrenninge multiscatter approximation
    phase.set<0>(CloudPhaseFunction(mu));
    phase.set<1>(CloudPhaseFunction(mu * WrenningePhaseScale));
    phase.set<2>(CloudPhaseFunction(mu * WrenningePhaseScale * WrenningePhaseScale));
    return phase;
}

// dl is the density sampled along the light ray for the given sample position.
// dC is the low lod sample of density at the given sample position.
float GetLightEnergy(const float dl, const float dC, const fvec4 &phase_probability) {
    // Wrenninge multi scatter approximation
    const auto exp_scale = fvec4(SKY_CLOUD_EXP_SCALE_R, SKY_CLOUD_EXP_SCALE_G, SKY_CLOUD_EXP_SCALE_B, 0.0f);
    const auto total_scale = fvec4(SKY_CLOUD_GAIN_R, SKY_CLOUD_GAIN_G, SKY_CLOUD_GAIN_B, 0.0f);
    const fvec4 intensity_curve = exp(-dl * exp_scale);
    return dot(total_scale * phase_probability, intensity_curve);
}

// Atmosphere
float AtmosphereHeight(const atmosphere_params_t &params, const fvec4 &position_ws, fvec4 &up_vector) {
    const fvec4 planet_center = fvec4(0, -params.planet_radius, 0, 0);
    up_vector = (position_ws - planet_center);
    const float height = length(up_vector);
    up_vector /= height;
    return height - params.planet_radius;
}

force_inline fvec4 AtmosphereDensity(const atmosphere_params_t &params, const float h) {
#if 0 // expf bug workaround (fp exception on unused simd lanes)
    const fvec4 density_rayleigh = exp(fvec4{-fmaxf(0.0f, h / params.rayleigh_height)});
    const fvec4 density_mie = exp(fvec4{-fmaxf(0.0f, h / params.mie_height)});
#elif 1
    const float density_rayleigh = fast_exp(-fmaxf(0.0f, h / params.rayleigh_height));
    const float density_mie = fast_exp(-fmaxf(0.0f, h / params.mie_height));
#else
    const float density_rayleigh = expf(-fmaxf(0.0f, h / params.rayleigh_height));
    const float density_mie = expf(-fmaxf(0.0f, h / params.mie_height));
#endif
    const float density_ozone = fmaxf(0.0f, 1.0f - fabsf(h - params.ozone_height_center) / params.ozone_half_width);

    return params.atmosphere_density * fvec4{density_rayleigh, density_mie, density_ozone, 0.0f};
}

struct atmosphere_medium_t {
    fvec4 scattering;
    fvec4 absorption;
    fvec4 extinction;

    fvec4 scattering_mie;
    fvec4 absorption_mie;
    fvec4 extinction_mie;

    fvec4 scattering_ray;
    fvec4 absorption_ray;
    fvec4 extinction_ray;

    fvec4 scattering_ozo;
    fvec4 absorption_ozo;
    fvec4 extinction_ozo;
};

force_inline atmosphere_medium_t SampleAtmosphereMedium(const atmosphere_params_t &params, const float h) {
    const fvec4 local_density = AtmosphereDensity(params, h);

    atmosphere_medium_t s;

    s.scattering_mie = local_density.get<1>() * fvec4{params.mie_scattering, vector_aligned};
    s.absorption_mie = local_density.get<1>() * fvec4{params.mie_absorption, vector_aligned};
    s.extinction_mie = local_density.get<1>() * fvec4{params.mie_extinction, vector_aligned};

    s.scattering_ray = local_density.get<0>() * fvec4{params.rayleigh_scattering, vector_aligned};
    s.absorption_ray = 0.0f;
    s.extinction_ray = s.scattering_ray + s.absorption_ray;

    s.scattering_ozo = 0.0;
    s.absorption_ozo = local_density.get<2>() * fvec4{params.ozone_absorption, vector_aligned};
    s.extinction_ozo = s.scattering_ozo + s.absorption_ozo;

    s.scattering = s.scattering_mie + s.scattering_ray + s.scattering_ozo;
    s.absorption = s.absorption_mie + s.absorption_ray + s.absorption_ozo;
    s.extinction = s.extinction_mie + s.extinction_ray + s.extinction_ozo;
    s.extinction.set<3>(1.0f); // make it safe divisor

    return s;
}

fvec4 SampleTransmittanceLUT(Span<const float> lut, fvec2 uv) {
    uv = uv * fvec2(SKY_TRANSMITTANCE_LUT_W, SKY_TRANSMITTANCE_LUT_H);
    auto iuv0 = ivec2(uv);
    iuv0 = clamp(iuv0, ivec2{0}, ivec2{SKY_TRANSMITTANCE_LUT_W - 1, SKY_TRANSMITTANCE_LUT_H - 1});
    const ivec2 iuv1 = min(iuv0 + 1, ivec2{SKY_TRANSMITTANCE_LUT_W - 1, SKY_TRANSMITTANCE_LUT_H - 1});

    const auto tr00 = fvec4(&lut[4 * (iuv0.get<1>() * SKY_TRANSMITTANCE_LUT_W + iuv0.get<0>())], vector_aligned),
               tr01 = fvec4(&lut[4 * (iuv0.get<1>() * SKY_TRANSMITTANCE_LUT_W + iuv1.get<0>())], vector_aligned),
               tr10 = fvec4(&lut[4 * (iuv1.get<1>() * SKY_TRANSMITTANCE_LUT_W + iuv0.get<0>())], vector_aligned),
               tr11 = fvec4(&lut[4 * (iuv1.get<1>() * SKY_TRANSMITTANCE_LUT_W + iuv1.get<0>())], vector_aligned);

    const fvec2 k = fract(uv);

    const fvec4 tr0 = tr01 * k.get<0>() + tr00 * (1.0f - k.get<0>()),
                tr1 = tr11 * k.get<0>() + tr10 * (1.0f - k.get<0>());

    return (tr1 * k.get<1>() + tr0 * (1.0f - k.get<1>()));
}

fvec4 SampleMultiscatterLUT(Span<const float> lut, fvec2 uv) {
    uv = fract(uv - 0.5f / SKY_MULTISCATTER_LUT_RES) * fvec2(SKY_MULTISCATTER_LUT_RES);
    auto iuv0 = ivec2(uv);
    iuv0 = clamp(iuv0, ivec2{0, 0}, ivec2{SKY_MULTISCATTER_LUT_RES - 1});
    const ivec2 iuv1 = min(iuv0 + 1, ivec2{SKY_MULTISCATTER_LUT_RES - 1});

    const auto ms00 = fvec4(&lut[4 * (iuv0.get<1>() * SKY_MULTISCATTER_LUT_RES + iuv0.get<0>())], vector_aligned),
               ms01 = fvec4(&lut[4 * (iuv0.get<1>() * SKY_MULTISCATTER_LUT_RES + iuv1.get<0>())], vector_aligned),
               ms10 = fvec4(&lut[4 * (iuv1.get<1>() * SKY_MULTISCATTER_LUT_RES + iuv0.get<0>())], vector_aligned),
               ms11 = fvec4(&lut[4 * (iuv1.get<1>() * SKY_MULTISCATTER_LUT_RES + iuv1.get<0>())], vector_aligned);

    const fvec2 k = fract(uv);

    const fvec4 ms0 = ms01 * k.get<0>() + ms00 * (1.0f - k.get<0>()),
                ms1 = ms11 * k.get<0>() + ms10 * (1.0f - k.get<0>());

    return (ms1 * k.get<1>() + ms0 * (1.0f - k.get<1>()));
}

force_inline fvec4 FetchWeatherTex(const int x, const int y) {
    return fvec4{float(__weather_tex[3 * (y * WEATHER_TEX_RES + x) + 0]),
                 float(__weather_tex[3 * (y * WEATHER_TEX_RES + x) + 1]),
                 float(__weather_tex[3 * (y * WEATHER_TEX_RES + x) + 2]), 0.0f};
}

fvec4 SampleWeatherTex(fvec4 uv) {
    uv = fract(uv - 0.5f / WEATHER_TEX_RES) * fvec4(WEATHER_TEX_RES);
    auto iuv0 = ivec4{uv};
    iuv0 = clamp(iuv0, ivec4{0}, ivec4{WEATHER_TEX_RES - 1});
    const ivec4 iuv1 = (iuv0 + 1) & ivec4{WEATHER_TEX_RES - 1};

    const fvec4 w00 = FetchWeatherTex(iuv0.get<0>(), iuv0.get<1>()),
                w01 = FetchWeatherTex(iuv1.get<0>(), iuv0.get<1>()),
                w10 = FetchWeatherTex(iuv0.get<0>(), iuv1.get<1>()),
                w11 = FetchWeatherTex(iuv1.get<0>(), iuv1.get<1>());

    const fvec4 k = fract(uv);

    const fvec4 w0 = w01 * k.get<0>() + w00 * (1.0f - k.get<0>()), w1 = w11 * k.get<0>() + w10 * (1.0f - k.get<0>());

    return (w1 * k.get<1>() + w0 * (1.0f - k.get<1>())) * (1.0f / 255.0f);
}

force_inline float Fetch3dNoiseTex(const int x, const int y, const int z) {
    return __3d_noise_tex[z * NOISE_3D_RES * NOISE_3D_RES + y * NOISE_3D_RES + x];
}

float Sample3dNoiseTex(fvec4 uvw) {
    uvw = fract(uvw - 0.5f / NOISE_3D_RES) * NOISE_3D_RES;
    ivec4 iuvw0 = ivec4(uvw);
    iuvw0 = clamp(iuvw0, ivec4{0}, ivec4{NOISE_3D_RES - 1});
    const ivec4 iuvw1 = (iuvw0 + 1) & ivec4{NOISE_3D_RES - 1};

    const float n000 = Fetch3dNoiseTex(iuvw0.get<0>(), iuvw0.get<1>(), iuvw0.get<2>()),
                n001 = Fetch3dNoiseTex(iuvw1.get<0>(), iuvw0.get<1>(), iuvw0.get<2>()),
                n010 = Fetch3dNoiseTex(iuvw0.get<0>(), iuvw1.get<1>(), iuvw0.get<2>()),
                n011 = Fetch3dNoiseTex(iuvw1.get<0>(), iuvw1.get<1>(), iuvw0.get<2>()),
                n100 = Fetch3dNoiseTex(iuvw0.get<0>(), iuvw0.get<1>(), iuvw1.get<2>()),
                n101 = Fetch3dNoiseTex(iuvw1.get<0>(), iuvw0.get<1>(), iuvw1.get<2>()),
                n110 = Fetch3dNoiseTex(iuvw0.get<0>(), iuvw1.get<1>(), iuvw1.get<2>()),
                n111 = Fetch3dNoiseTex(iuvw1.get<0>(), iuvw1.get<1>(), iuvw1.get<2>());

    const fvec4 k = fract(uvw);

    const float n00x = (1.0f - k.get<0>()) * n000 + k.get<0>() * n001,
                n01x = (1.0f - k.get<0>()) * n010 + k.get<0>() * n011,
                n10x = (1.0f - k.get<0>()) * n100 + k.get<0>() * n101,
                n11x = (1.0f - k.get<0>()) * n110 + k.get<0>() * n111;

    const float n0xx = (1.0f - k.get<1>()) * n00x + k.get<1>() * n01x,
                n1xx = (1.0f - k.get<1>()) * n10x + k.get<1>() * n11x;

    return ((1.0f - k.get<2>()) * n0xx + k.get<2>() * n1xx) / 255.0f;
}

force_inline fvec4 FetchCurlTex(const int x, const int y) {
    return fvec4{float(__curl_tex[3 * (y * CURL_TEX_RES + x) + 0]), float(__curl_tex[3 * (y * CURL_TEX_RES + x) + 1]),
                 float(__curl_tex[3 * (y * CURL_TEX_RES + x) + 2]), 0.0f};
}

fvec4 SampleCurlTex(fvec4 uv) {
    uv = fract(uv - 0.5f / CURL_TEX_RES) * fvec4(CURL_TEX_RES);
    auto iuv0 = ivec4{uv};
    iuv0 = clamp(iuv0, ivec4{0}, ivec4{CURL_TEX_RES - 1, CURL_TEX_RES - 1, 0, 0});
    const ivec4 iuv1 = (iuv0 + 1) & ivec4{CURL_TEX_RES - 1, CURL_TEX_RES - 1, 0, 0};

    const fvec4 m00 = FetchCurlTex(iuv0.get<0>(), iuv0.get<1>()), m01 = FetchCurlTex(iuv1.get<0>(), iuv0.get<1>()),
                m10 = FetchCurlTex(iuv0.get<0>(), iuv1.get<1>()), m11 = FetchCurlTex(iuv1.get<0>(), iuv1.get<1>());

    const fvec4 k = fract(uv);
    const fvec4 m0 = m01 * k.get<0>() + m00 * (1.0f - k.get<0>()), m1 = m11 * k.get<0>() + m10 * (1.0f - k.get<0>());

    return srgb_to_linear((m1 * k.get<1>() + m0 * (1.0f - k.get<1>())) * (1.0f / 255.0f));
}

// Taken from https://github.com/armory3d/armory_ci/blob/master/build_untitled/compiled/Shaders/world_pass.frag.glsl
float GetDensityHeightGradientForPoint(float height, float cloud_type) {
    const auto stratusGrad = fvec4(0.02f, 0.05f, 0.09f, 0.11f);
    const auto stratocumulusGrad = fvec4(0.02f, 0.2f, 0.48f, 0.625f);
    const auto cumulusGrad = fvec4(0.01f, 0.0625f, 0.78f, 1.0f);
    float stratus = 1.0f - clamp(cloud_type * 2.0f, 0, 1);
    float stratocumulus = 1.0f - fabsf(cloud_type - 0.5f) * 2.0f;
    float cumulus = clamp(cloud_type - 0.5f, 0, 1) * 2.0f;
    fvec4 cloudGradient = stratusGrad * stratus + stratocumulusGrad * stratocumulus + cumulusGrad * cumulus;
    return smoothstep(cloudGradient.get<0>(), cloudGradient.get<1>(), height) -
           smoothstep(cloudGradient.get<2>(), cloudGradient.get<3>(), height);
}

float GetCloudsDensity(const atmosphere_params_t &params, fvec4 local_position, float &out_local_height,
                       float &out_height_fraction, fvec4 &out_up_vector) {
    out_local_height = AtmosphereHeight(params, local_position, out_up_vector);
    out_height_fraction =
        (out_local_height - params.clouds_height_beg) / (params.clouds_height_end - params.clouds_height_beg);

    if (out_height_fraction < 0.0f || out_height_fraction > 1.0f) {
        return 0.0f;
    }

    const fvec4 weather_uv =
        SKY_CLOUDS_OFFSET_SCALE * fvec4{local_position.get<0>() + params.clouds_offset_x,
                                        local_position.get<2>() + params.clouds_offset_z, 0.0f, 0.0f};
    const fvec4 weather_sample = SampleWeatherTex(weather_uv);

    float cloud_coverage = Ray::mix(weather_sample.get<2>(), weather_sample.get<1>(), params.clouds_variety);
    cloud_coverage = remap(cloud_coverage, saturate(1.0f - params.clouds_density + 0.5f * out_height_fraction));

    const float cloud_type = weather_sample.get<0>();
    cloud_coverage *= GetDensityHeightGradientForPoint(out_height_fraction, cloud_type);

    if (out_height_fraction > 1.0f || cloud_coverage < 0.01f) {
        return 0.0f;
    }

    local_position /= 1.5f * (params.clouds_height_end - params.clouds_height_beg);

    const fvec4 curl_read0 = SampleCurlTex(8.0f * fvec4{local_position.get<0>(), local_position.get<2>(), 0.0f, 0.0f});
    local_position += curl_read0 * out_height_fraction * 0.25f;

    fvec4 curl_read1 = SampleCurlTex(16.0f * fvec4{local_position.get<1>(), local_position.get<0>(), 0.0f, 0.0f});
    curl_read1 = fvec4{curl_read1.get<1>(), curl_read1.get<2>(), curl_read1.get<0>(), 0.0f};
    local_position += curl_read1 * (1.0f - out_height_fraction) * 0.05f;

    // Additional micromovement
    local_position += fvec4{params.clouds_flutter_x, 0.0f, params.clouds_flutter_z, 0.0f};

    const float noise_read = Sample3dNoiseTex(local_position);
    const float edge_min = 0.6f * noise_read;
    const float edge_width = fmaxf((1.0f - edge_min) * (1.0f - SKY_CLOUDS_EDGE_SHARPNESS), 1e-4f);
    return 3.0f * Ray::mix(fmaxf(0.0f, 1.0f - cloud_type * 2.0f), 1.0f, out_height_fraction) *
           saturate((cloud_coverage - edge_min) / edge_width);
}

float TraceCloudShadow(const atmosphere_params_t &params, const float rand_offset, fvec4 ray_start,
                       const fvec4 &ray_dir) {
    const fvec4 clouds_intersection = CloudsIntersection(params, ray_start, ray_dir);
    if (clouds_intersection.get<3>() > 0) {
        // Always cover the whole shell chord: grazing sun chords reach tens of km, a fixed 16 m
        // step marches out of the deck and lets light through (shafts along the horizon).
        const int SampleCount = 64;

        const float StepSize =
            (clouds_intersection.get<3>() - fmaxf(clouds_intersection.get<1>(), 0.0f)) / float(SampleCount);
        fvec4 pos = ray_start + (fmaxf(clouds_intersection.get<1>(), 0.0f) + rand_offset * StepSize) * ray_dir;

        float ret = 0.0f;
        for (int i = 0; i < SampleCount; ++i) {
            float local_height, height_fraction;
            fvec4 up_vector;
            const float local_density = GetCloudsDensity(params, pos, local_height, height_fraction, up_vector);
            ret += local_density;
            pos += ray_dir * StepSize;
        }

        return SKY_CLOUD_EXTINCTION * ret * StepSize;
    }
    return 0.0f;
}

// https://www.shadertoy.com/view/NtsBzB
fvec4 stars_hash(fvec4 p) {
    p = fvec4{dot(p, fvec4{127.1f, 311.7f, 74.7f, 0.0f}), dot(p, fvec4{269.5f, 183.3f, 246.1f, 0.0f}),
              dot(p, fvec4{113.5f, 271.9f, 124.6f, 0.0f}), 0.0f};

    p.set<0>(sinf(p.get<0>()));
    p.set<1>(sinf(p.get<1>()));
    p.set<2>(sinf(p.get<2>()));

    return -1.0f + 2.0f * fract(p * 43758.5453123f);
}

float stars_noise(const fvec4 &p) {
    fvec4 i = floor(p);
    fvec4 f = fract(p);

    fvec4 u = f * f * (3.0f - 2.0f * f);

    return Ray::mix(
        Ray::mix(
            Ray::mix(dot(stars_hash(i + fvec4(0.0f, 0.0f, 0.0f, 0.0f)), f - fvec4(0.0f, 0.0f, 0.0f, 0.0f)),
                     dot(stars_hash(i + fvec4(1.0f, 0.0f, 0.0f, 0.0f)), f - fvec4(1.0f, 0.0f, 0.0f, 0.0f)), u.get<0>()),
            Ray::mix(dot(stars_hash(i + fvec4(0.0f, 1.0f, 0.0f, 0.0f)), f - fvec4(0.0f, 1.0f, 0.0f, 0.0f)),
                     dot(stars_hash(i + fvec4(1.0f, 1.0f, 0.0f, 0.0f)), f - fvec4(1.0f, 1.0f, 0.0f, 0.0f)), u.get<0>()),
            u.get<1>()),
        Ray::mix(
            Ray::mix(dot(stars_hash(i + fvec4(0.0f, 0.0f, 1.0f, 0.0f)), f - fvec4(0.0f, 0.0f, 1.0f, 0.0f)),
                     dot(stars_hash(i + fvec4(1.0f, 0.0f, 1.0f, 0.0f)), f - fvec4(1.0f, 0.0f, 1.0f, 0.0f)), u.get<0>()),
            Ray::mix(dot(stars_hash(i + fvec4(0.0f, 1.0f, 1.0f, 0.0f)), f - fvec4(0.0f, 1.0f, 1.0f, 0.0f)),
                     dot(stars_hash(i + fvec4(1.0f, 1.0f, 1.0f, 0.0f)), f - fvec4(1.0f, 1.0f, 1.0f, 0.0f)), u.get<0>()),
            u.get<1>()),
        u.get<2>());
}

force_inline fvec4 FetchMoonTex(const int x, const int y) {
    return fvec4{float(__moon_tex[3 * (y * MOON_TEX_W + x) + 0]), float(__moon_tex[3 * (y * MOON_TEX_W + x) + 1]),
                 float(__moon_tex[3 * (y * MOON_TEX_W + x) + 2]), 0.0f};
}

fvec4 SampleMoonTex(fvec4 uv) {
    uv = uv * fvec4(MOON_TEX_W, MOON_TEX_H, 0, 0);
    auto iuv0 = ivec4{uv};
    iuv0 = clamp(iuv0, ivec4{0}, ivec4{MOON_TEX_W - 1, MOON_TEX_H - 1, 0, 0});
    const ivec4 iuv1 = (iuv0 + 1) & ivec4{MOON_TEX_W - 1, MOON_TEX_H - 1, 0, 0};

    const fvec4 m00 = FetchMoonTex(iuv0.get<0>(), iuv0.get<1>()), m01 = FetchMoonTex(iuv1.get<0>(), iuv0.get<1>()),
                m10 = FetchMoonTex(iuv0.get<0>(), iuv1.get<1>()), m11 = FetchMoonTex(iuv1.get<0>(), iuv1.get<1>());

    const fvec4 k = fract(uv);
    const fvec4 m0 = m01 * k.get<0>() + m00 * (1.0f - k.get<0>()), m1 = m11 * k.get<0>() + m10 * (1.0f - k.get<0>());

    return srgb_to_linear((m1 * k.get<1>() + m0 * (1.0f - k.get<1>())) * (1.0f / 255.0f));
}

force_inline fvec4 FetchCirrusTex(const int x, const int y) {
    return fvec4{float(__cirrus_tex[2 * (y * CIRRUS_TEX_RES + x) + 0]),
                 float(__cirrus_tex[2 * (y * CIRRUS_TEX_RES + x) + 1]), 0.0f, 0.0f};
}

fvec4 SampleCirrusTex(fvec4 uv) {
    uv = uv * fvec4(CIRRUS_TEX_RES, CIRRUS_TEX_RES, 0, 0);
    auto iuv0 = ivec4{uv};
    iuv0 = clamp(iuv0, ivec4{0}, ivec4{CIRRUS_TEX_RES - 1, CIRRUS_TEX_RES - 1, 0, 0});
    const ivec4 iuv1 = (iuv0 + 1) & ivec4{CIRRUS_TEX_RES - 1, CIRRUS_TEX_RES - 1, 0, 0};

    const fvec4 m00 = FetchCirrusTex(iuv0.get<0>(), iuv0.get<1>()), m01 = FetchCirrusTex(iuv1.get<0>(), iuv0.get<1>()),
                m10 = FetchCirrusTex(iuv0.get<0>(), iuv1.get<1>()), m11 = FetchCirrusTex(iuv1.get<0>(), iuv1.get<1>());

    const fvec4 k = fract(uv);
    const fvec4 m0 = m01 * k.get<0>() + m00 * (1.0f - k.get<0>()), m1 = m11 * k.get<0>() + m10 * (1.0f - k.get<0>());

    return srgb_to_linear((m1 * k.get<1>() + m0 * (1.0f - k.get<1>())) * (1.0f / 255.0f));
}
// Bake AA: cell-average moon radiance = integral of the surface radiance over the cap/cell intersection (tensor GL8
// over meridian spans and mu=cos(theta)) divided by the cell solid angle
fvec4 MoonDiskRadiance(const atmosphere_params_t &params, const fvec4 &ray_start, const fvec4 &light_dir,
                       const fvec4 &light_color_point, const moon_disc_aa_t &aa) {
    cap_cell_span spans[GL_N];
    const int span_count =
        CollectCapCellSpans(aa.cap_dir, aa.ang_radius, aa.theta0, aa.theta1, aa.phi0, aa.phi1, spans);

    const fvec4 moon_center = fvec4{params.moon_dir, vector_aligned} * params.moon_distance;
    const fvec4 moon_surface_radiance = light_color_point * (SKY_MOON_TEX_SCALE / PI);

    fvec4 integral = 0.0f;
    for (int i = 0; i < span_count; ++i) {
        const fvec2 sincos_phi = portable_sincos(spans[i].phi);
        const float mu_beg = portable_cos(spans[i].theta_hi), mu_end = portable_cos(spans[i].theta_lo);
        const float mu_mid = 0.5f * (mu_beg + mu_end), mu_half = 0.5f * (mu_end - mu_beg);
        for (int j = 0; j < GL_N; ++j) {
            const float mu = mu_mid + mu_half * gl_nodes[j];
            const float sin_theta = sqrtf(fmaxf(1.0f - mu * mu, 0.0f));
            const fvec4 dir{sin_theta * sincos_phi.get<1>(), mu, sin_theta * sincos_phi.get<0>(), 0.0f};

            float t = MoonIntersection(params, ray_start, dir).get<0>();
            if (t <= 0.0f) { // directions inside the cap hit the moon sphere; nearest-point guard only
                t = fmaxf(dot(moon_center - ray_start, dir), 0.0f);
            }
            const fvec4 moon_normal = normalize(ray_start + t * dir - moon_center);

            const float theta = portable_acosf(clamp(moon_normal.get<1>(), -1.0f, 1.0f)) / PI;
            float phi = portable_atan2f(moon_normal.get<2>(), moon_normal.get<0>());
            if (phi < 0.0f) {
                phi += 2.0f * PI;
            }

            const fvec4 albedo = SampleMoonTex(fvec4(fract(0.5f * phi / PI), theta, 0, 0));
            const float w = spans[i].w_phi * gl_weights[j] * mu_half;
            integral += fmaxf(dot(moon_normal, light_dir), 0.0f) * albedo * moon_surface_radiance * w;
        }
    }

    const float omega_cell = (portable_cos(aa.theta0) - portable_cos(aa.theta1)) * (aa.phi1 - aa.phi0);
    return integral / fmaxf(omega_cell, 1e-12f);
}

} // namespace Ref

} // namespace Ray

Ray::Ref::fvec4 Ray::Ref::IntegrateOpticalDepth(const atmosphere_params_t &params, const fvec4 &ray_start,
                                                const fvec4 &ray_dir) {
    fvec2 intersection = AtmosphereIntersection(params, ray_start, ray_dir);
    float ray_length = intersection[1];

    const int SampleCount = 64;
    float step_size = ray_length / SampleCount;

    fvec4 optical_depth = 0.0f;

    for (int i = 0; i < SampleCount; i++) {
        fvec4 local_pos = ray_start + ray_dir * (i + 0.5f) * step_size, up_vector;
        const float local_height = AtmosphereHeight(params, local_pos, up_vector);
        const atmosphere_medium_t medium = SampleAtmosphereMedium(params, local_height);
        optical_depth += medium.extinction * step_size;
    }

    return optical_depth;
}

template <bool UniformPhase>
std::pair<Ray::Ref::fvec4, Ray::Ref::fvec4> Ray::Ref::IntegrateScatteringMain(
    const atmosphere_params_t &params, const fvec4 &ray_start, const fvec4 &ray_dir, float ray_length,
    const fvec4 &light_dir, const fvec4 &moon_dir, const fvec4 &moon_irradiance, const fvec4 &light_color,
    Span<const float> transmittance_lut, Span<const float> multiscatter_lut, const float rand_offset_main,
    const float rand_offset_shadow, const int sample_count, const bool use_clouds_shadow, fvec4 &inout_transmittance) {
    const fvec2 atm_intersection = AtmosphereIntersection(params, ray_start, ray_dir);
    ray_length = fminf(ray_length, atm_intersection.get<1>());
    const fvec2 planet_intersection = PlanetIntersection(params, ray_start, ray_dir);
    if (planet_intersection.get<0>() > 0) {
        ray_length = fminf(ray_length, planet_intersection.get<0>());
    }

    const float costh = dot(ray_dir, light_dir);
    const float phase_r = PhaseRayleigh(costh), phase_m = PhaseMie(costh);

    const float moon_costh = dot(ray_dir, moon_dir);
    const float moon_phase_r = PhaseRayleigh(moon_costh), moon_phase_m = PhaseMie(moon_costh);

    const float phase_uniform = 1.0f / (4.0f * PI);

    fvec4 radiance = 0.0f, multiscat_as_1 = 0.0f;

    //
    // Atmosphere
    //
    const float step_size = ray_length / float(sample_count);
    float ray_time = rand_offset_main * step_size;
    for (int i = 0; i < sample_count; ++i) {
        const fvec4 local_position = ray_start + ray_dir * ray_time;
        fvec4 up_vector;
        const float local_height = AtmosphereHeight(params, local_position, up_vector);
        const atmosphere_medium_t medium = SampleAtmosphereMedium(params, local_height);
        const fvec4 optical_depth = medium.extinction * step_size;
        const fvec4 local_transmittance = fast_exp(-optical_depth);

        fvec4 S = 0.0f;

        if (light_dir.get<1>() > -0.025f) {
            // main light contribution
            const float view_zenith_cos_angle = dot(light_dir, up_vector);
            const fvec2 uv =
                LutTransmittanceParamsToUv(params, local_height + params.planet_radius, view_zenith_cos_angle);
            const fvec4 light_transmittance = SampleTransmittanceLUT(transmittance_lut, uv);

            const fvec2 _planet_intersection = PlanetIntersection(params, local_position, light_dir);
            float planet_shadow = _planet_intersection.get<0>() > 0 ? 0.0f : 1.0f;
            if (use_clouds_shadow && planet_shadow > 0.0f) {
                planet_shadow *= expf(-TraceCloudShadow(params, rand_offset_shadow, local_position, light_dir));
            }

            fvec4 multiscattered_lum = 0.0f;
            if (!multiscatter_lut.empty() && SKY_SINGLE_SCATTER == 0) {
                fvec2 _uv =
                    saturate(fvec2(view_zenith_cos_angle * 0.5f + 0.5f, local_height / params.atmosphere_height));
                _uv = fvec2(from_unit_to_sub_uvs(_uv.get<0>(), SKY_MULTISCATTER_LUT_RES),
                            from_unit_to_sub_uvs(_uv.get<1>(), SKY_MULTISCATTER_LUT_RES));

                multiscattered_lum = SampleMultiscatterLUT(multiscatter_lut, _uv);
            }

            const fvec4 phase_times_scattering =
                UniformPhase ? medium.scattering * phase_uniform
                             : medium.scattering_ray * phase_r + medium.scattering_mie * phase_m;
            S += planet_shadow *
                 (light_transmittance * phase_times_scattering + multiscattered_lum * medium.scattering) *
                 light_color;
        } else if (params.moon_radius > 0.0f) {
            // moon reflection contribution
            const float view_zenith_cos_angle = dot(moon_dir, up_vector);
            const fvec2 uv =
                LutTransmittanceParamsToUv(params, local_height + params.planet_radius, view_zenith_cos_angle);
            const fvec4 light_transmittance = SampleTransmittanceLUT(transmittance_lut, uv);

            float cloud_shadow = 1.0f;
            if (use_clouds_shadow) {
                cloud_shadow = expf(-TraceCloudShadow(params, rand_offset_shadow, local_position, moon_dir));
            }

            fvec4 multiscattered_lum = 0.0f;
            if (!multiscatter_lut.empty() && SKY_SINGLE_SCATTER == 0) {
                fvec2 _uv =
                    saturate(fvec2(view_zenith_cos_angle * 0.5f + 0.5f, local_height / params.atmosphere_height));
                _uv = fvec2(from_unit_to_sub_uvs(_uv.get<0>(), SKY_MULTISCATTER_LUT_RES),
                            from_unit_to_sub_uvs(_uv.get<1>(), SKY_MULTISCATTER_LUT_RES));

                multiscattered_lum = SampleMultiscatterLUT(multiscatter_lut, _uv);
            }

            const fvec4 phase_times_scattering =
                medium.scattering_ray * moon_phase_r + medium.scattering_mie * moon_phase_m;
            S += moon_irradiance *
                 cloud_shadow * (light_transmittance * phase_times_scattering + multiscattered_lum * medium.scattering);
        }

        // 1 is the integration of luminance over the 4pi of a sphere, and assuming an isotropic phase function
        // of 1.0/(4*PI)
        const fvec4 MS = medium.scattering * 1.0f;
        const fvec4 MS_int = (MS - MS * local_transmittance) / medium.extinction;
        multiscat_as_1 += inout_transmittance * MS_int;

        const fvec4 S_int = (S - S * local_transmittance) / medium.extinction;
        radiance += inout_transmittance * S_int;

        inout_transmittance *= local_transmittance;

        ray_time += step_size;
    }

    //
    // Ground 'floor'
    //
    if (planet_intersection.get<0>() > 0) {
        const fvec4 local_position = ray_start + ray_dir * planet_intersection.get<0>();
        fvec4 up_vector;
        const float local_height = AtmosphereHeight(params, local_position, up_vector);

        const float view_zenith_cos_angle = dot(light_dir, up_vector);
        const fvec2 uv = LutTransmittanceParamsToUv(params, local_height + params.planet_radius, view_zenith_cos_angle);
        const fvec4 light_transmittance = SampleTransmittanceLUT(transmittance_lut, uv);
        radiance += fvec4{params.ground_albedo, vector_aligned} * saturate(dot(up_vector, light_dir)) *
                    inout_transmittance * light_transmittance * light_color;
    }

    return std::pair{radiance, multiscat_as_1};
}

template std::pair<Ray::Ref::fvec4, Ray::Ref::fvec4> Ray::Ref::IntegrateScatteringMain<false>(
    const atmosphere_params_t &params, const fvec4 &ray_start, const fvec4 &ray_dir, float ray_length,
    const fvec4 &light_dir, const fvec4 &moon_dir, const fvec4 &moon_irradiance, const fvec4 &light_color,
    Span<const float> transmittance_lut, Span<const float> multiscatter_lut, float rand_offset_main,
    float rand_offset_shadow, int sample_count, bool use_clouds_shadow, fvec4 &inout_transmittance);
template std::pair<Ray::Ref::fvec4, Ray::Ref::fvec4> Ray::Ref::IntegrateScatteringMain<true>(
    const atmosphere_params_t &params, const fvec4 &ray_start, const fvec4 &ray_dir, float ray_length,
    const fvec4 &light_dir, const fvec4 &moon_dir, const fvec4 &moon_irradiance, const fvec4 &light_color,
    Span<const float> transmittance_lut, Span<const float> multiscatter_lut, float rand_offset_main,
    float rand_offset_shadow, int sample_count, bool use_clouds_shadow, fvec4 &inout_transmittance);
Ray::Ref::fvec4 Ray::Ref::IntegrateScattering(const atmosphere_params_t &params, fvec4 ray_start, const fvec4 &ray_dir,
                                              float ray_length, const fvec4 &light_dir, const float light_angle,
                                              const fvec4 &light_color, const fvec4 &light_color_point,
                                              Span<const float> transmittance_lut, Span<const float> multiscatter_lut,
                                              uint32_t rand_hash, float sun_disc_coverage,
                                              const moon_disc_aa_t *moon_disc_aa) {
    const fvec2 atm_intersection = AtmosphereIntersection(params, ray_start, ray_dir);
    ray_length = fminf(ray_length, atm_intersection.get<1>());
    if (atm_intersection.get<0>() > 0) {
        // Advance ray to the atmosphere entry point
        ray_start += ray_dir * atm_intersection.get<0>();
        ray_length -= atm_intersection.get<0>();
    }

    const fvec2 planet_intersection = PlanetIntersection(params, ray_start, ray_dir);
    if (planet_intersection.get<0>() > 0) {
        ray_length = fminf(ray_length, planet_intersection.get<0>());
    }

    if (ray_length <= 0.0f) {
        return fvec4{0.0f};
    }

    const fvec2 moon_intersection = MoonIntersection(params, ray_start, ray_dir);
    fvec4 moon_dir = fvec4{params.moon_dir, vector_aligned};
    const fvec4 moon_point = moon_dir * params.moon_distance + 0.5f * light_dir * params.moon_radius;
    const fvec4 moon_irradiance =
        MoonIrradiance(params, light_dir, fvec4{params.moon_dir, vector_aligned}, light_color_point);
    moon_dir = normalize(moon_point);

    const float costh = dot(ray_dir, light_dir);
    const fvec4 phase_w = PhaseWrenninge(costh);

    const float moon_costh = dot(ray_dir, moon_dir);
    const fvec4 moon_phase_w = PhaseWrenninge(moon_costh);

    const float light_brightness = light_color.get<0>() + light_color.get<1>() + light_color.get<2>();

    fvec4 total_radiance = 0.0f, total_transmittance = 1.0f;

    const fvec4 clouds_intersection = CloudsIntersection(params, ray_start, ray_dir);

    const float rand_offset_main = construct_float(rand_hash);
    rand_hash = hash(rand_hash);
    const float rand_offset_shadow = construct_float(rand_hash);

    //
    // Atmosphere before clouds
    //
    if (clouds_intersection.get<1>() > 0 && light_brightness > 0.0f) {
        const float pre_atmosphere_ray_length = fminf(ray_length, clouds_intersection.get<1>());

        total_radiance += IntegrateScatteringMain(params, ray_start, ray_dir, pre_atmosphere_ray_length, light_dir,
                                                  moon_dir, moon_irradiance, light_color_point, transmittance_lut,
                                                  multiscatter_lut, rand_offset_main, rand_offset_shadow,
                                                  SKY_PRE_ATMOSPHERE_SAMPLE_COUNT, true, total_transmittance)
                              .first;
    }

    //
    // Main clouds
    //
    if (planet_intersection.get<0>() < 0 && clouds_intersection.get<1>() > 0 && params.clouds_density > 0.0f &&
        light_brightness > 0.0f && ray_dir.get<1>() > SKY_CLOUDS_HORIZON_CUTOFF) {

        float clouds_ray_length = fminf(ray_length, clouds_intersection.get<3>());
        fvec4 clouds_ray_start = ray_start + ray_dir * clouds_intersection.get<1>();
        clouds_ray_length -= clouds_intersection.get<1>();

        if (clouds_ray_length > 0.0f) {
            const float step_size = clouds_ray_length / float(SKY_CLOUDS_SAMPLE_COUNT);

            fvec4 local_position = clouds_ray_start + (rand_offset_main * step_size) * ray_dir;
            rand_hash = hash(rand_hash);

            fvec4 clouds = 0.0f;

            // NOTE: We assume transmittance is constant along the clouds range (~500m)
            fvec4 light_transmittance, moon_transmittance, multiscattered_lum = 0.0f, moon_multiscattered_lum = 0.0f;
            {
                fvec4 up_vector;
                const float local_height = AtmosphereHeight(params, local_position, up_vector);
                {
                    const float view_zenith_cos_angle = dot(light_dir, up_vector);
                    const fvec2 uv =
                        LutTransmittanceParamsToUv(params, local_height + params.planet_radius, view_zenith_cos_angle);
                    light_transmittance = SampleTransmittanceLUT(transmittance_lut, uv);

                    if (!multiscatter_lut.empty() && SKY_SINGLE_SCATTER == 0) {
                        fvec2 _uv = saturate(
                            fvec2(view_zenith_cos_angle * 0.5f + 0.5f, local_height / params.atmosphere_height));
                        _uv = fvec2(from_unit_to_sub_uvs(_uv.get<0>(), SKY_MULTISCATTER_LUT_RES),
                                    from_unit_to_sub_uvs(_uv.get<1>(), SKY_MULTISCATTER_LUT_RES));

                        multiscattered_lum = SampleMultiscatterLUT(multiscatter_lut, _uv);
                    }
                }
                {
                    const float view_zenith_cos_angle = dot(moon_dir, up_vector);
                    const fvec2 uv =
                        LutTransmittanceParamsToUv(params, local_height + params.planet_radius, view_zenith_cos_angle);
                    moon_transmittance = SampleTransmittanceLUT(transmittance_lut, uv);

                    if (!multiscatter_lut.empty() && SKY_SINGLE_SCATTER == 0) {
                        fvec2 _uv = saturate(
                            fvec2(view_zenith_cos_angle * 0.5f + 0.5f, local_height / params.atmosphere_height));
                        _uv = fvec2(from_unit_to_sub_uvs(_uv.get<0>(), SKY_MULTISCATTER_LUT_RES),
                                    from_unit_to_sub_uvs(_uv.get<1>(), SKY_MULTISCATTER_LUT_RES));

                        moon_multiscattered_lum = SampleMultiscatterLUT(multiscatter_lut, _uv);
                    }
                }
            }

            fvec4 transmittance_before = total_transmittance;

            for (int i = 0; i < SKY_CLOUDS_SAMPLE_COUNT; ++i) {
                float local_height, height_fraction;
                fvec4 up_vector;
                const float local_density =
                    GetCloudsDensity(params, local_position, local_height, height_fraction, up_vector);
                if (local_density > 0.0f) {
                    const float local_transmittance = expf(-SKY_CLOUD_EXTINCTION * local_density * step_size);
                    const float ambient_visibility = (0.75f + 1.5f * fmaxf(0.0f, height_fraction - 0.1f));

                    if (light_dir.get<1>() > -0.025f) {
                        // main light contribution
                        const fvec2 _planet_intersection = PlanetIntersection(params, local_position, light_dir);
                        const float planet_shadow = _planet_intersection.get<0>() > 0 ? 0.0f : 1.0f;
                        const float cloud_shadow =
                            TraceCloudShadow(params, rand_offset_shadow, local_position, light_dir);

                        const float light_term = SKY_SINGLE_SCATTER != 0 ? expf(-cloud_shadow) * CloudPhaseFunction(costh)
                                                                         : GetLightEnergy(cloud_shadow, local_density, phase_w);
                        clouds += total_transmittance *
                                  (planet_shadow * light_term +
                                    SKY_CLOUD_AMBIENT_GAIN * ambient_visibility * multiscattered_lum) *
                                  (1.0f - local_transmittance) * light_transmittance * light_color_point;
                    } else if (params.moon_radius > 0.0f) {
                        // moon reflection contribution
                        const float cloud_shadow =
                            TraceCloudShadow(params, rand_offset_shadow, local_position, moon_dir);

                        const float ss_term = expf(-cloud_shadow) * CloudPhaseFunction(moon_costh);
                        const float light_term = SKY_SINGLE_SCATTER != 0 ? ss_term
                                                                         : GetLightEnergy(cloud_shadow, local_density, moon_phase_w);
                        clouds += moon_irradiance * total_transmittance *
                                  (light_term +
                                    SKY_CLOUD_AMBIENT_GAIN * ambient_visibility * moon_multiscattered_lum) *
                                  (1.0f - local_transmittance) * moon_transmittance;
                    }

                    total_transmittance *= local_transmittance;
                    if (hsum(total_transmittance) < 0.01f) {
                        break;
                    }
                }
                local_position += ray_dir * step_size;
            }

            // NOTE: totally arbitrary cloud blending
            float cloud_blend = linstep(SKY_CLOUDS_HORIZON_CUTOFF + 0.25f, SKY_CLOUDS_HORIZON_CUTOFF, ray_dir.get<1>());
            cloud_blend = 1.0f - powf(cloud_blend, 5.0f);

            total_radiance += cloud_blend * clouds;
            total_transmittance = mix(transmittance_before, total_transmittance, cloud_blend);
        }
    }

    //
    // Cirrus clouds
    //
    // Cirrus is not modeled by the PT integrator, so the SS comparison mode excludes it too
    if (SKY_SINGLE_SCATTER == 0 && planet_intersection.get<0>() < 0 && clouds_intersection.get<1>() > 0 && params.cirrus_clouds_amount > 0.0f &&
        light_brightness > 0.0f) {
        fvec4 cirrus_coords =
            3e-4f * fvec4{params.clouds_offset_z, params.clouds_offset_x, 0, 0} +
            0.8f * (fvec4{ray_dir.get<2>(), ray_dir.get<0>(), 0, 0}) / (fabsf(ray_dir.get<1>()) + 0.02f);
        cirrus_coords.set<1>(cirrus_coords.get<1>() + 1.75f);

        float noise_read =
            1.0f -
            Sample3dNoiseTex(fract(fvec4{0.0f, cirrus_coords.get<0>() * 0.03f, cirrus_coords.get<1>() * 0.03f, 0.0f}));
        noise_read =
            saturate(noise_read - 1.0f + params.cirrus_clouds_amount * 0.6f) / (params.cirrus_clouds_amount + 1e-9f);

        float dC = 1.2f * smoothstep(0.0f, 1.0f, noise_read) * SampleCirrusTex(fract(cirrus_coords * 0.5f)).get<0>();

        //
        cirrus_coords.set<0>(cirrus_coords.get<0>() + 0.25f);
        noise_read =
            1.0f -
            Sample3dNoiseTex(fract(fvec4{0.7f, cirrus_coords.get<0>() * 0.02f, cirrus_coords.get<1>() * 0.02f, 0.0f}));
        noise_read =
            saturate(noise_read - 1.0f + params.cirrus_clouds_amount * 0.7f) / (params.cirrus_clouds_amount + 1e-9f);

        dC += 0.6f * smoothstep(0.0f, 1.0f, noise_read) * SampleCirrusTex(fract(cirrus_coords * 0.25f)).get<1>();

        fvec4 local_position = ray_start + ray_dir * params.cirrus_clouds_height;

        fvec4 light_transmittance, moon_transmittance;
        {
            fvec4 up_vector;
            const float local_height = AtmosphereHeight(params, local_position, up_vector);
            {
                const float view_zenith_cos_angle = dot(light_dir, up_vector);
                const fvec2 uv =
                    LutTransmittanceParamsToUv(params, local_height + params.planet_radius, view_zenith_cos_angle);
                light_transmittance = SampleTransmittanceLUT(transmittance_lut, uv);
            }
            {
                const float view_zenith_cos_angle = dot(moon_dir, up_vector);
                const fvec2 uv =
                    LutTransmittanceParamsToUv(params, local_height + params.planet_radius, view_zenith_cos_angle);
                moon_transmittance = SampleTransmittanceLUT(transmittance_lut, uv);
            }
        }

        if (light_dir.get<1>() > -0.025f) {
            total_radiance += total_transmittance * GetLightEnergy(0.002f, dC, phase_w) * light_transmittance * dC *
                              light_color_point;
        } else if (params.moon_radius > 0.0f) {
            total_radiance += moon_irradiance * total_transmittance * GetLightEnergy(0.002f, dC, moon_phase_w) *
                              moon_transmittance * dC;
        }
        total_transmittance *= expf(-dC * 0.002f * 1000.0f);
    }

    if (hsum(total_transmittance) < 0.001f) {
        return total_radiance;
    }

    //
    // Main atmosphere
    //
    if (planet_intersection.get<0>() < 0 && light_brightness > 0.0f) {
        float main_ray_length = ray_length;
        fvec4 main_ray_start = ray_start + ray_dir * clouds_intersection.get<3>();
        main_ray_length -= clouds_intersection.get<1>();

        total_radiance += IntegrateScatteringMain(params, main_ray_start, ray_dir, main_ray_length, light_dir, moon_dir,
                                                  moon_irradiance, light_color_point, transmittance_lut,
                                                  multiscatter_lut, 0.5f /* no random offset */, rand_offset_shadow,
                                                  SKY_MAIN_ATMOSPHERE_SAMPLE_COUNT, false, total_transmittance)
                              .first;
    }

    //
    // Sun disk (bake directional light into the texture)
    //
    if (light_angle > 0.0f && planet_intersection.get<0>() < 0.0f && light_brightness > 0.0f) {
        // Bake: analytic cap/cell coverage replaces the smoothstep edge hack
        float sun_coeff;
        if (sun_disc_coverage >= 0.0f) {
            sun_coeff = sun_disc_coverage;
        } else {
            const float cos_theta = cosf(fmaxf(light_angle, SKY_SUN_MIN_ANGLE));
            const float smooth_blend_val = fminf(SKY_SUN_BLEND_VAL, 1.0f - cos_theta);
            sun_coeff = smoothstep(cos_theta - smooth_blend_val, cos_theta + smooth_blend_val, costh);
        }
        total_radiance += total_transmittance * sun_coeff * light_color;
    }

    // Bake AA: does the moon disc overlap this cell (drives star suppression and the moon term)
    const bool moon_cell_hit = moon_disc_aa != nullptr &&
                               CapCellIntersects(moon_disc_aa->cap_dir, moon_disc_aa->ang_radius, moon_disc_aa->theta0,
                                                 moon_disc_aa->theta1, moon_disc_aa->phi0, moon_disc_aa->phi1);

    //
    // Stars
    //
    if (params.stars_brightness > 0.0f && planet_intersection.get<0>() < 0 && moon_intersection.get<0>() < 0 &&
        !moon_cell_hit) {
        total_radiance +=
            total_transmittance *
            (powf(clamp(stars_noise(ray_dir * 400.0f), 0.0f, 1.0f), SKY_STARS_THRESHOLD) * params.stars_brightness);
    }

    //
    // Moon
    //
    if (planet_intersection.get<0>() < 0 && params.moon_radius > 0.0f && light_brightness > 0.0f) {
        if (moon_cell_hit) {
            // Bake: cell-average moon radiance over the exact covered region
            total_radiance +=
                total_transmittance * MoonDiskRadiance(params, ray_start, light_dir, light_color_point, *moon_disc_aa);
        } else if (moon_intersection.get<0>() > 0) {
            const fvec4 moon_center = fvec4{params.moon_dir, vector_aligned} * params.moon_distance;
            const fvec4 moon_normal = normalize(ray_start + moon_intersection.get<0>() * ray_dir - moon_center);

            const float theta = portable_acosf(clamp(moon_normal.get<1>(), -1.0f, 1.0f)) / PI;

            float phi = portable_atan2f(moon_normal.get<2>(), moon_normal.get<0>());
            if (phi < 0) {
                phi += 2 * PI;
            }
            if (phi > 2 * PI) {
                phi -= 2 * PI;
            }

            const float u = fract(0.5f * phi / PI);

            const fvec4 uvs = fvec4(u, theta, 0, 0);
            const fvec4 albedo = SampleMoonTex(uvs);

            // Lambert reflection of the sunlight by the lunar surface (the texture is the albedo, scaled to
            // absolute reflectance): radiance = albedo * sun_irradiance * cos(incidence_angle) / PI
            const fvec4 moon_surface_radiance = light_color_point * (SKY_MOON_TEX_SCALE / PI);

            total_radiance +=
                total_transmittance * fmaxf(dot(moon_normal, light_dir), 0.0f) * albedo * moon_surface_radiance;
        }
    }

    return total_radiance;
}

void Ray::Ref::UvToLutTransmittanceParams(const atmosphere_params_t &params, const fvec2 uv, float &view_height,
                                          float &view_zenith_cos_angle) {
    const float top_radius = params.planet_radius + params.atmosphere_height;

    const float x_mu = uv.get<0>(), x_r = uv.get<1>();

    const float H = sqrtf(top_radius * top_radius - params.planet_radius * params.planet_radius);
    const float rho = H * x_r;
    view_height = sqrtf(rho * rho + params.planet_radius * params.planet_radius);

    const float d_min = top_radius - view_height;
    const float d_max = rho + H;
    const float d = d_min + x_mu * (d_max - d_min);
    view_zenith_cos_angle = d == 0.0f ? 1.0f : (H * H - rho * rho - d * d) / (2.0f * view_height * d);
    view_zenith_cos_angle = clamp(view_zenith_cos_angle, -1.0f, 1.0f);
}

Ray::Ref::fvec2 Ray::Ref::LutTransmittanceParamsToUv(const atmosphere_params_t &params, const float view_height,
                                                     const float view_zenith_cos_angle) {
    const float top_radius = params.planet_radius + params.atmosphere_height;

    const float H = sqrtf(fmaxf(0.0f, top_radius * top_radius - params.planet_radius * params.planet_radius));
    const float rho = sqrtf(fmaxf(0.0f, view_height * view_height - params.planet_radius * params.planet_radius));

    const float discriminant =
        view_height * view_height * (view_zenith_cos_angle * view_zenith_cos_angle - 1.0f) + top_radius * top_radius;
    const float d =
        fmaxf(0.0f, (-view_height * view_zenith_cos_angle + sqrtf(discriminant))); // Distance to atmosphere boundary

    const float d_min = top_radius - view_height;
    const float d_max = rho + H;
    const float x_mu = (d - d_min) / (d_max - d_min);
    const float x_r = rho / H;

    return fvec2{x_mu, x_r};
}

void Ray::Ref::ShadeSky(const pass_settings_t &ps, const float limit, Span<const hit_data_t> inters,
                        Span<const ray_data_t> rays, const scene_data_t &sc, const int iteration, const int img_w,
                        color_rgba_t *out_color) {
    assert(inters.size() == rays.size());
    const uint32_t rand_seed = hash(iteration);
    for (uint32_t i = 0, n = uint32_t(rays.size()); i < n; ++i) {
        const ray_data_t &r = rays[i];
        const hit_data_t &inter = inters[i];

        const int x = (r.xy >> 16) & 0x0000ffff;
        const int y = r.xy & 0x0000ffff;

        const uint32_t px_hash = hash(r.xy);
        const uint32_t rand_hash = hash_combine(px_hash, rand_seed);

        const float env_map_rotation = is_indirect(r.depth) ? sc.env.env_map_rotation : sc.env.back_map_rotation;
        const fvec4 I = {r.d[0] * cosf(env_map_rotation) - r.d[2] * sinf(env_map_rotation), r.d[1],
                         r.d[0] * sinf(env_map_rotation) + r.d[2] * cosf(env_map_rotation), 0.0f};

        float pdf_factor;
        if (USE_HIERARCHICAL_NEE) {
            // inter.u == 0 on no-sky-pick lanes: keep pdf_factor finite, IEEE inf would poison cos_theta*pdf
            // (0*inf)
            pdf_factor =
                (get_total_depth(r.depth) < ps.max_total_depth) ? 1.0f / (inter.u > 0.0f ? inter.u : FLT_EPS) : -1.0f;
        } else {
            pdf_factor = (get_total_depth(r.depth) < ps.max_total_depth) ? float(sc.li_indices.size()) : -1.0f;
        }

        fvec4 color = 0.0f;
        if (!sc.dir_lights.empty()) {
            for (const uint32_t li_index : sc.dir_lights) {
                const light_t &l = sc.lights[li_index];

                const fvec4 light_dir = {l.dir.dir[0], l.dir.dir[1], l.dir.dir[2], 0.0f};
                const fvec4 light_col = {l.col[0], l.col[1], l.col[2], 0.0f};
                fvec4 light_col_point = light_col;
                if (l.dir.tan_angle != 0.0f) {
                    const float radius = l.dir.tan_angle;
                    light_col_point *= (PI * radius * radius);
                }

                color +=
                    IntegrateScattering(sc.env.atmosphere, fvec4{0.0f, sc.env.atmosphere.viewpoint_height, 0.0f, 0.0f},
                                        I, MAX_DIST, light_dir, l.dir.angle, light_col, light_col_point,
                                        sc.sky_transmittance_lut, sc.sky_multiscatter_lut, rand_hash);
            }
        } else if (sc.env.atmosphere.stars_brightness > 0.0f) {
            // Use fake lightsource (to light up the moon)
            const fvec4 light_dir = {0.0f, -1.0f, 0.0f, 0.0f}, light_col = {144809.859f, 129443.617f, 127098.89f, 0.0f};

            color += IntegrateScattering(sc.env.atmosphere, fvec4{0.0f, sc.env.atmosphere.viewpoint_height, 0.0f, 0.0f},
                                         I, MAX_DIST, light_dir, 0.0f, light_col, light_col, sc.sky_transmittance_lut,
                                         sc.sky_multiscatter_lut, rand_hash);
        }

        if (USE_NEE && sc.env.light_index != 0xffffffff && pdf_factor >= 0.0f && is_indirect(r.depth)) {
            if (sc.env.qtree_levels) {
                const auto *qtree_mips = reinterpret_cast<const fvec4 *const *>(sc.env.qtree_mips);

                const float light_pdf =
                    Evaluate_EnvQTree(env_map_rotation, qtree_mips, sc.env.qtree_levels, I) / pdf_factor;
                const float bsdf_pdf = r.pdf;

                const float mis_weight = power_heuristic(bsdf_pdf, light_pdf);
                color *= mis_weight;
            } else {
                const float light_pdf = 0.5f / (PI * pdf_factor);
                const float bsdf_pdf = r.pdf;

                const float mis_weight = power_heuristic(bsdf_pdf, light_pdf);
                color *= mis_weight;
            }
        }

        color *= fvec4{r.c[0], r.c[1], r.c[2], 0.0f};
        const float sum = hsum(color);
        if (sum > limit) {
            color *= (limit / sum);
        }

        out_color[y * img_w + x].v[0] += color[0];
        out_color[y * img_w + x].v[1] += color[1];
        out_color[y * img_w + x].v[2] += color[2];
        out_color[y * img_w + x].v[3] = 1.0f;
    }
}

void Ray::Ref::ShadeSkyPrimary(const pass_settings_t &ps, Span<const hit_data_t> inters, Span<const ray_data_t> rays,
                               const scene_data_t &sc, const int iteration, const int img_w, color_rgba_t *out_color) {
    const float limit = (ps.clamp_direct != 0.0f) ? 3.0f * ps.clamp_direct : FLT_MAX;
    ShadeSky(ps, limit, inters, rays, sc, iteration, img_w, out_color);
}

void Ray::Ref::ShadeSkySecondary(const pass_settings_t &ps, const float clamp_direct, Span<const hit_data_t> inters,
                                 Span<const ray_data_t> rays, const scene_data_t &sc, int iteration, int img_w,
                                 color_rgba_t *out_color) {
    const float limit = (clamp_direct != 0.0f) ? 3.0f * clamp_direct : FLT_MAX;
    ShadeSky(ps, limit, inters, rays, sc, iteration, img_w, out_color);
}
