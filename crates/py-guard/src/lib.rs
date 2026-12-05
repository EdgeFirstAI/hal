// SPDX-FileCopyrightText: Copyright 2026 Au-Zone Technologies
// SPDX-License-Identifier: Apache-2.0

//! `#[py_guard]`: runs PyO3 methods and functions under a panic guard.
//!
//! Place the attribute directly above `#[pymethods]` or `#[pyfunction]`:
//!
//! ```ignore
//! #[py_guard]
//! #[pymethods]
//! impl PyThing {
//!     fn len(&self) -> usize { self.items.len() }
//! }
//!
//! #[py_guard]
//! #[pyfunction]
//! fn version() -> String { env!("CARGO_PKG_VERSION").to_string() }
//! ```
//!
//! On an `impl` block every method is rewritten; on a function, that
//! function. Each body runs inside [`std::panic::catch_unwind`], and a caught
//! panic returns `Err(PyRuntimeError("internal error"))`.
//!
//! Return types change as follows; Python sees the same signature:
//!
//! - no return type becomes `PyResult<()>`;
//! - a `Result<T, E>` (any path ending in `Result` or `PyResult`) is kept, and
//!   the panic error is converted with `E: From<PyErr>`;
//! - any other `T` becomes `PyResult<T>`.
//!
//! Attributes on the methods (`#[new]`, `#[getter]`, `#[setter]`,
//! `#[staticmethod]`, `#[classmethod]`, `#[classattr]`, `#[pyo3(...)]`) and
//! associated constants are kept unchanged.

use proc_macro::TokenStream;
use proc_macro2::TokenStream as TokenStream2;
use quote::quote;
use syn::spanned::Spanned;
use syn::{parse_macro_input, parse_quote, Block, ImplItem, Item, ReturnType, Signature, Type};

/// Runs every method of a `#[pymethods]` block, or a `#[pyfunction]`, under a
/// panic guard. See the crate documentation.
#[proc_macro_attribute]
pub fn py_guard(attr: TokenStream, item: TokenStream) -> TokenStream {
    if !attr.is_empty() {
        let attr = TokenStream2::from(attr);
        return syn::Error::new(attr.span(), "#[py_guard] takes no arguments")
            .to_compile_error()
            .into();
    }
    let mut item = parse_macro_input!(item as Item);
    match &mut item {
        Item::Impl(block) => {
            for member in &mut block.items {
                if let ImplItem::Fn(method) = member {
                    guard(&mut method.sig, &mut method.block);
                }
            }
        }
        Item::Fn(function) => guard(&mut function.sig, &mut function.block),
        other => {
            return syn::Error::new(
                other.span(),
                "#[py_guard] applies to a #[pymethods] impl block or a #[pyfunction]",
            )
            .to_compile_error()
            .into();
        }
    }
    quote!(#item).into()
}

/// Whether `ty` is a path whose last segment is `Result` or `PyResult`.
fn is_result(ty: &Type) -> bool {
    match ty {
        Type::Path(path) => path
            .path
            .segments
            .last()
            .is_some_and(|s| s.ident == "Result" || s.ident == "PyResult"),
        Type::Group(group) => is_result(&group.elem),
        Type::Paren(paren) => is_result(&paren.elem),
        _ => false,
    }
}

/// Rewrites `sig` and `block` so the body runs under `catch_unwind`.
fn guard(sig: &mut Signature, block: &mut Block) {
    let (body_ty, returns_result): (Type, bool) = match &sig.output {
        ReturnType::Type(_, ty) => ((**ty).clone(), is_result(ty)),
        ReturnType::Default => (parse_quote!(()), false),
    };
    let ok = if returns_result {
        quote!(__py_guard_value)
    } else {
        sig.output = parse_quote!(-> ::pyo3::PyResult<#body_ty>);
        quote!(::std::result::Result::Ok(__py_guard_value))
    };
    let guarded: Block = parse_quote!({
        match ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(
            move || -> #body_ty #block,
        )) {
            ::std::result::Result::Ok(__py_guard_value) => #ok,
            ::std::result::Result::Err(_) => ::std::result::Result::Err(
                ::std::convert::From::from(
                    ::pyo3::exceptions::PyRuntimeError::new_err("internal error"),
                ),
            ),
        }
    });
    *block = guarded;
}
