/**
 * Main-slot model/provider pairing rules.
 *
 * The Settings → Model picker lets the provider and the model be chosen
 * independently. Without these guards a provider-only switch kept the old
 * model, and the mismatched pair (e.g. LM Studio + a Gemini model) was
 * persisted as the session runtime and failed on the next query.
 */

/** Model to keep after switching to a provider: the previous one when the
 *  provider serves it, otherwise the provider's first (curated) model. */
export function pickModelForProvider(models: readonly string[], previous: string): string {
  return models.includes(previous) ? previous : (models[0] ?? '')
}

/** Whether `model` can be applied to a provider with `models` on offer.
 *  A provider with no known models (needs setup, or a free-form custom
 *  endpoint) does not constrain the choice. */
export function modelFitsProvider(models: readonly string[], model: string): boolean {
  return models.length === 0 || models.includes(model)
}
