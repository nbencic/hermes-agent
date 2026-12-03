import { describe, expect, it } from 'vitest'

import { modelFitsProvider, pickModelForProvider } from './model-selection'

describe('pickModelForProvider', () => {
  it('keeps the current model when the provider serves it', () => {
    expect(pickModelForProvider(['gemini-4-hydrogen', 'gemini-3.8-flash'], 'gemini-3.8-flash')).toBe(
      'gemini-3.8-flash'
    )
  })

  it('falls back to the provider first model when it does not', () => {
    expect(pickModelForProvider(['gemma-4-26b-a4b-it'], 'gemini-4-hydrogen')).toBe('gemma-4-26b-a4b-it')
  })

  it('clears the model when the provider has none (unconfigured)', () => {
    expect(pickModelForProvider([], 'gemini-4-hydrogen')).toBe('')
  })
})

describe('modelFitsProvider', () => {
  it('rejects a model the provider does not serve', () => {
    expect(modelFitsProvider(['gemma-4-26b-a4b-it'], 'gemini-4-hydrogen')).toBe(false)
  })

  it('accepts a served model', () => {
    expect(modelFitsProvider(['gemma-4-26b-a4b-it'], 'gemma-4-26b-a4b-it')).toBe(true)
  })

  it('does not constrain free-form providers with no catalog', () => {
    expect(modelFitsProvider([], 'anything-goes')).toBe(true)
  })
})
