#![cfg_attr(verus_only, verifier::loop_isolation(false))]
use super::*;
#[cfg(verus_only)]
use foundation::tracked::knowledge_of;
#[cfg(verus_only)]
use transfer_core::transport::slot_matches;
use transfer_core::transport::Statement;

verus! {

broadcast use {
    vstd::map::group_map_lemmas,
    vstd::imap::group_imap_lemmas,
    vstd::iset::group_iset_lemmas,
};

impl CacheCore {
    pub fn allocate_version(&mut self) -> (r: Result<VersionId, CoreError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).frames_spec() == old(self).frames_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
            match r {
                Err(e) => e == CoreError::SequenceExhausted && old(self).next_version_seq_spec()
                    == old(self).version_seq_limit_spec() && *final(self) == *old(self),
                Ok(v) => v == (VersionId {
                    origin_node: old(self).node_id_spec(),
                    seq: old(self).next_version_seq_spec(),
                }) && v.well_formed() && v != VersionId::NONE && !old(
                    self,
                ).frames_spec().versions_spec()@.contains_key(v)
                    && final(self).next_version_seq_spec() == old(self).next_version_seq_spec() + 1,
            },
    {
        if self.next_version_seq >= self.version_seq_limit {
            return Err(CoreError::SequenceExhausted);
        }
        let seq = self.next_version_seq;
        self.next_version_seq = seq + 1;
        Ok(VersionId { origin_node: self.node_id, seq })
    }

    /// Reserve a ready frame on `tier` with a freshly allocated version and check
    /// out its exclusive `SlotToken` while keeping `CacheCore::well_formed()` true.
    pub fn begin_write(&mut self, tier: TierId, key: ObjectKey) -> (r: Result<
        (WriteHandle, Tracked<SlotToken>),
        CoreError,
    >)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().preserves_initializing(&old(self).frames_spec(), None),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok((handle, tok)) => {
                    let f = handle.frame;
                    let g = final(self).frames_spec().frame(f);
                    let m = final(self).frames_spec().meta(f);
                    &&& tier.valid(old(self).tiers_spec().len())
                    &&& handle.tier == tier
                    &&& handle.key == key
                    &&& handle.slot@ == g.slot
                    &&& handle.version == (VersionId {
                        origin_node: old(self).node_id_spec(),
                        seq: old(self).next_version_seq_spec(),
                    })
                    &&& handle.version.well_formed() && handle.version != VersionId::NONE
                    &&& !old(self).frames_spec().versions_spec()@.contains_key(handle.version)
                    &&& final(self).next_version_seq_spec() == old(self).next_version_seq_spec() + 1
                    &&& old(self).frames_spec().meta(f).state == STATE_EMPTY
                    &&& f.0 < final(self).frames_spec().metas_spec().len()
                    &&& m.state == STATE_INITIALIZING && !m.queued()
                    &&& g.tier == tier && g.bound_key == Some(key)
                    &&& g.bound_version == Some(handle.version)
                    &&& g.token is None
                    &&& slot_is_owned(tok@, final(self).instance_id(), g.slot.loc)
                    &&& write_admitted(slot_frontier(tok@), final(self).citations())
                },
            },
    {
        if tier.as_index() >= self.tiers.len() {
            return Err(CoreError::UnsupportedTier);
        }
        if self.frames.ready_queue[tier.as_index()].is_empty() {
            return Err(CoreError::CapacityExhausted);
        }
        if self.next_version_seq >= self.version_seq_limit {
            return Err(CoreError::SequenceExhausted);
        }
        let seq = self.next_version_seq;
        let version = VersionId { origin_node: self.node_id, seq };
        let ghost v = self.kernel_view();
        let (f, tok) = self.frames.reserve_ready_with_token(
            tier,
            key,
            version,
            &self.timelines,
            Ghost(v),
        )?;
        let ghost slot = self.frames.frame(f).slot;
        self.next_version_seq = seq + 1;
        proof {
            Self::lemma_same_directory_preserves_state(
                &self.catalog,
                &old(self).frames,
                &self.frames,
                v,
                v,
            );
        }
        Ok((WriteHandle { frame: f, tier, key, version, slot: Ghost(slot) }, tok))
    }

    /// Reserve a ready frame on `tier` for an existing `version` and check out its
    /// exclusive `SlotToken` while keeping `CacheCore::well_formed()` true.
    pub fn begin_write_version(&mut self, tier: TierId, key: ObjectKey, version: VersionId) -> (r:
        Result<(WriteHandle, Tracked<SlotToken>), CoreError>)
        requires
            old(self).well_formed(),
        ensures
            final(self).well_formed(),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().preserves_initializing(&old(self).frames_spec(), None),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            match r {
                Err(_) => *final(self) == *old(self),
                Ok((handle, tok)) => {
                    let f = handle.frame;
                    let g = final(self).frames_spec().frame(f);
                    let m = final(self).frames_spec().meta(f);
                    &&& tier.valid(old(self).tiers_spec().len())
                    &&& handle.tier == tier
                    &&& handle.key == key
                    &&& handle.slot@ == g.slot
                    &&& handle.version == version
                    &&& version.well_formed() && version != VersionId::NONE
                    &&& (version.origin_node != old(self).node_id_spec() || version.seq < old(
                        self,
                    ).next_version_seq_spec() || version.seq >= old(self).version_seq_limit_spec())
                    &&& old(self).frames_spec().meta(f).state == STATE_EMPTY
                    &&& f.0 < final(self).frames_spec().metas_spec().len()
                    &&& m.state == STATE_INITIALIZING && !m.queued()
                    &&& g.tier == tier && g.bound_key == Some(key)
                    &&& g.bound_version == Some(version)
                    &&& g.token is None
                    &&& slot_is_owned(tok@, final(self).instance_id(), g.slot.loc)
                    &&& write_admitted(slot_frontier(tok@), final(self).citations())
                },
            },
    {
        if tier.as_index() >= self.tiers.len() {
            return Err(CoreError::UnsupportedTier);
        }
        if !version.well_formed() || (version.origin_node == 0 && version.seq == 0) {
            return Err(CoreError::InvalidArgument);
        }
        if version.origin_node == self.node_id && version.seq >= self.next_version_seq
            && version.seq < self.version_seq_limit {
            return Err(CoreError::InvalidArgument);
        }
        let ghost v = self.kernel_view();
        let (f, tok) = self.frames.reserve_ready_with_token(
            tier,
            key,
            version,
            &self.timelines,
            Ghost(v),
        )?;
        let ghost slot = self.frames.frame(f).slot;
        proof {
            Self::lemma_same_directory_preserves_state(
                &self.catalog,
                &old(self).frames,
                &self.frames,
                v,
                v,
            );
        }
        Ok((WriteHandle { frame: f, tier, key, version, slot: Ghost(slot) }, tok))
    }

    /// Change the eventual catalog key of a checked-out initializing frame.
    pub fn rebind_initializing_key(&mut self, handle: &mut WriteHandle, new_key: ObjectKey)
        requires
            old(self).well_formed(),
            old(self).remote_write_pending(*old(handle)),
        ensures
            final(self).well_formed(),
            final(self).remote_write_pending(*final(handle)),
            *final(handle) == (WriteHandle { key: new_key, ..*old(handle) }),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().preserves_initializing(
                &old(self).frames_spec(), Some(old(handle).frame),
            ),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            final(self).frames_spec().metas_spec() == old(self).frames_spec().metas_spec(),
            final(self).frames_spec().frame(old(handle).frame)
                == (FrameGhost { bound_key: Some(new_key), ..old(self).frames_spec().frame(old(handle).frame) }),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
    {
        let ghost v = self.kernel_view();
        self.frames.rebind_initializing_key(handle.frame, new_key, Ghost(v));
        handle.key = new_key;
        proof {
            reveal(FrameTable::same_directory);
            reveal(FrameTable::same_other_pins);
            Self::lemma_same_directory_preserves_state(
                &self.catalog, &old(self).frames, &self.frames, v, v,
            );
        }
    }

    /// Re-install the checked-out `SlotToken` and publish `handle.frame` into the
    /// catalog in one atomic transaction.
    pub fn finish_write(
        &mut self,
        handle: WriteHandle,
        Tracked(tok): Tracked<SlotToken>,
        writer_ticket: Ticket,
        Ghost(cert): Ghost<ValueCertificate>,
    )
        requires
            old(self).well_formed(),
            handle.frame.0 < old(self).frames_spec().metas_spec().len(),
            old(self).frames_spec().meta(handle.frame).state == STATE_INITIALIZING,
            !old(self).frames_spec().meta(handle.frame).queued(),
            old(self).frames_spec().frame(handle.frame).token is None,
            old(self).frames_spec().frame(handle.frame).slot == handle.slot@,
            slot_is_owned(tok, old(self).instance_id(), handle.slot@.loc),
            slot_frontier(tok).readers.is_empty(),
            slot_frontier(tok).last_writer == Some(cert.writer),
            old(self).frames_spec().versions_spec()@.contains_key(
                old(self).frames_spec().frame(handle.frame).bound_version.unwrap(),
            ) ==> old(self).frames_spec().versions_spec()@[old(self).frames_spec().frame(
                handle.frame,
            ).bound_version.unwrap()] == cert.bytes,
            old(self).frames_spec().frame(handle.frame).bound_version.unwrap().origin_node != old(
                self,
            ).node_id_spec() || old(self).frames_spec().frame(
                handle.frame,
            ).bound_version.unwrap().seq < old(self).next_version_seq_spec() || old(
                self,
            ).frames_spec().frame(handle.frame).bound_version.unwrap().seq >= old(
                self,
            ).version_seq_limit_spec(),
            cert.slot == handle.slot@,
            cert.bytes.len() == cert.slot.slot_len,
            old(self).timelines_spec().issued(
                writer_ticket.timeline_id(),
                writer_ticket.sequence(),
            ),
            writer_ticket != Ticket::NONE,
            cert.writer == old(self).timelines_spec().events_spec()@[(
                writer_ticket.timeline_id(),
                writer_ticket.sequence(),
            )],
            replica_valid(old(self).ledger_spec()@, old(self).node(), cert),
            old(self).citations().contains(cert.writer),
        ensures
            final(self).well_formed(),
            old(self).spec_spec()@.versions_monotonic(final(self).spec_spec()@),
            final(self).spec_spec()@.versions == old(self).spec_spec()@.versions.insert(
                old(self).frames_spec().frame(handle.frame).bound_version.unwrap(),
                cert.bytes,
            ),
            final(self).spec_spec()@.catalog == old(self).spec_spec()@.catalog.insert(
                old(self).frames_spec().frame(handle.frame).bound_key.unwrap(),
                old(self).frames_spec().frame(handle.frame).bound_version.unwrap(),
            ),
            final(self).frames_spec().meta(handle.frame).state == STATE_PUBLISHED,
            final(self).frames_spec().frame(handle.frame).bound_version == old(
                self,
            ).frames_spec().frame(handle.frame).bound_version,
            final(self).frames_spec().frame(handle.frame).cert == Some(cert),
            final(self).frames_spec().same_layout(&old(self).frames_spec()),
            final(self).frames_spec().preserves_initializing(
                &old(self).frames_spec(),
                Some(handle.frame),
            ),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            forall|g: FrameId|
                g != handle.frame && g.0 < old(self).frames_spec().metas_spec().len() ==> {
                    &&& (#[trigger] final(self).frames_spec().frame(g)) == old(
                        self,
                    ).frames_spec().frame(g)
                    &&& final(self).frames_spec().meta(g).active_fenced_leases == old(
                        self,
                    ).frames_spec().meta(g).active_fenced_leases
                },
            final(self).catalog_spec().slot(
                old(self).frames_spec().frame(handle.frame).bound_key.unwrap(),
                old(self).frames_spec().frame(handle.frame).tier.index() as int,
            ) == Some(handle.frame),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
    {
        let f = handle.frame;
        let ghost v = self.kernel_view();
        let ghost bound_key = self.frames.frame(f).bound_key.unwrap();
        let ghost bound_ver = self.frames.frame(f).bound_version.unwrap();
        proof {
            assert(self.frames.valid_frame(f, v));
        }
        self.catalog.publish_frame_with_token(
            &mut self.frames,
            f,
            Tracked(tok),
            writer_ticket,
            Ghost(cert),
            Ghost(v),
        );
        proof {
            self.spec = Ghost(Self::service(&self.frames, &self.catalog));
            self.preserve_after_publish(*old(self), f, bound_key, bound_ver, cert, v);
            assert(self.frames.valid_frame(f, v));
            assert(self.frames.meta(f).active_fenced_leases == old(self).frames.meta(
                f,
            ).active_fenced_leases);
        }
    }

    /// Authority remains checked out while a peer owns the write capability.
    pub open spec fn remote_write_pending(&self, handle: WriteHandle) -> bool {
        &&& handle.frame.0 < self.frames_spec().metas_spec().len()
        &&& self.frames_spec().meta(handle.frame).state == STATE_INITIALIZING
        &&& !self.frames_spec().meta(handle.frame).queued()
        &&& self.frames_spec().frame(handle.frame).token is None
        &&& self.frames_spec().frame(handle.frame).slot == handle.slot@
        &&& self.frames_spec().frame(handle.frame).tier == handle.tier
        &&& self.frames_spec().frame(handle.frame).bound_key == Some(handle.key)
        &&& self.frames_spec().frame(handle.frame).bound_version == Some(handle.version)
    }

    /// Publish an initializing frame after hardware revocation and the return
    /// of its owned token. The received statement accounts for the writer and
    /// the post-write flush reader independently of local timeline tickets.
    #[verifier::rlimit(100)]
    pub fn finish_remote_write(
        &mut self,
        handle: WriteHandle,
        Tracked(tok): Tracked<SlotToken>,
        Tracked(statement): Tracked<Statement>,
        Tracked(revoked): Tracked<RevokedMap>,
        Tracked(binding): Tracked<VersionBinding>,
        Ghost(cert): Ghost<ValueCertificate>,
        Tracked(instance): Tracked<&TransferInstance>,
    )
        requires
            old(self).well_formed(),
            old(self).all_versions_bound(),
            old(self).remote_write_pending(handle),
            instance.id() == old(self).instance_id(),
            statement.valid(instance.id(), old(self).node()),
            complete_receipts_map(statement.submitted),
            knowledge_of(old(self).node(), statement.closure()).subset_of(statement.knows.set()),
            slot_matches(tok, instance.id(), handle.slot@, statement.closure()),
            slot_frontier(tok).last_writer == Some(cert.writer),
            cert.slot == handle.slot@,
            revoked.instance_id() == instance.id(),
            statement_replica_valid(
                statement.submitted,
                statement.succeeded,
                revoked,
                statement.facts,
                cert,
            ),
            binding.instance_id() == cluster_version_instance_id(),
            binding.key() == (handle.version.origin_node as NodeId, handle.version.seq),
            binding.value() == cert.bytes,
            handle.version.origin_node != old(self).node_id_spec() || handle.version.seq < old(
                self,
            ).next_version_seq_spec() || handle.version.seq >= old(self).version_seq_limit_spec(),
        ensures
            final(self).well_formed(),
            final(self).all_versions_bound(),
            final(self).spec_spec()@.versions == old(self).spec_spec()@.versions.insert(
                handle.version,
                cert.bytes,
            ),
            final(self).spec_spec()@.catalog == old(self).spec_spec()@.catalog.insert(
                handle.key,
                handle.version,
            ),
            final(self).frames_spec().meta(handle.frame).state == STATE_PUBLISHED,
            final(self).frames_spec().meta(handle.frame).last_write_ticket == Ticket::NONE,
            final(self).frames_spec().frame(handle.frame).token == Some(tok),
            final(self).frames_spec().frame(handle.frame).bound_version == Some(handle.version),
            final(self).frames_spec().frame(handle.frame).cert == Some(cert),
            final(self).catalog_spec().slot(handle.key, handle.tier.index() as int) == Some(
                handle.frame,
            ),
            final(self).frames_spec().same_layout(&old(self).frames_spec()),
            final(self).frames_spec().preserves_initializing(
                &old(self).frames_spec(),
                Some(handle.frame),
            ),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).instance_id() == old(self).instance_id(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).kernel_view().extends(old(self).kernel_view()),
            statement.submitted.map().submap_of(final(self).ledger_spec()@.submitted.map()),
            write_admitted(slot_frontier(tok), final(self).citations()),
    {
        hide(replica_valid);
        hide(CacheCore::well_formed);
        self.verify_version_binding(handle.version, Tracked(&binding));
        let ghost closure = statement.closure();
        let tracked mut owned = tok;
        self.merge_peer_statement(
            Tracked(statement.submitted),
            Tracked(statement.knows),
            Tracked(statement.succeeded),
            Tracked(instance),
        );
        self.record_revoked_map(Tracked(revoked));
        let ghost before_publish = *self;
        let ghost v = self.kernel_view();
        let f = handle.frame;
        proof {
            assert forall|e| #[trigger]
                closure.contains(e) implies statement.submitted.dom().contains(e) by {
                if !statement.facts.contains(e) {
                    let p = choose|p|
                        statement.facts.contains(p)
                            && #[trigger] statement.submitted.map()[p].preds.contains(e);
                    assert(statement.submitted.dom().contains(p));
                    assert(statement.submitted.map()[p].preds.subset_of(statement.submitted.dom()));
                }
            }
            reveal(CacheCore::well_formed);
            reveal(replica_valid);
            assert(closure.subset_of(self.citations()));
            assert(statement.facts.subset_of(self.citations()));
            lemma_statement_valid_in_receiver_ledger(
                v.ledger,
                v.node,
                statement.submitted,
                statement.succeeded,
                revoked,
                statement.facts,
                cert,
            );
            let ghost w = cert.writer;
            let ghost loc = cert.slot.loc;
            if exists|e: TransferEvent|
                v.ledger.submitted.dom().contains(e) && (
                #[trigger] v.ledger.submitted.map()[e]).access.writes.contains(loc) && e != w
                    && !v.ledger.submitted.map()[w].preds.contains(e) {
                let e = choose|e: TransferEvent|
                    v.ledger.submitted.dom().contains(e) && (
                    #[trigger] v.ledger.submitted.map()[e]).access.writes.contains(loc) && e != w
                        && !v.ledger.submitted.map()[w].preds.contains(e);
                instance.slot_writer_is_latest(w, e, &mut owned, &self.ledger.borrow().submitted);
                assert(false);
            }
            assert forall|h, run|
                foundation::history::reachable(h) && foundation::value::valid_run(h, run)
                    && ledger_consistent_with_history(
                    v.ledger,
                    v.node,
                    h,
                    run,
                ) implies #[trigger] certificate_valid_in(cert, h, run)
                && recorded_writer_certified(cert, v.ledger, v.node, h) by {
                assert(certificate_valid_in(cert, h, run));
                assert(v.ledger.submitted.map()[w].access.writes.contains(loc)) by {
                    assert((h.access)(w).writes.contains(loc));
                }
                assert forall|e: TransferEvent|
                    v.ledger.submitted.dom().contains(e) && (#[trigger] (h.access)(
                        e,
                    )).writes.contains(loc) && e != w implies (h.happens_before)(e, w) by {
                    assert(v.ledger.submitted.map()[e].access == (h.access)(e));
                }
            }
            assert(replica_valid(v.ledger, v.node, cert));
            assert(self.frames.valid_frame(f, v));
        }
        self.catalog.publish_frame_with_token(
            &mut self.frames,
            f,
            Tracked(owned),
            Ticket::NONE,
            Ghost(cert),
            Ghost(v),
        );
        proof {
            self.spec = Ghost(Self::service(&self.frames, &self.catalog));
            self.preserve_after_publish(before_publish, f, handle.key, handle.version, cert, v);
        }
        self.register_version_binding(handle.version, Tracked(binding));
    }

    /// Return a checked-out `SlotToken` on an aborted/failed write and move the
    /// frame back to `ready_queue`.
    pub fn abort_write(&mut self, handle: WriteHandle, Tracked(tok): Tracked<SlotToken>)
        requires
            old(self).well_formed(),
            handle.frame.0 < old(self).frames_spec().metas_spec().len(),
            old(self).frames_spec().meta(handle.frame).state == STATE_INITIALIZING,
            old(self).frames_spec().frame(handle.frame).tier == handle.tier,
            old(self).frames_spec().frame(handle.frame).slot == handle.slot@,
            !old(self).frames_spec().meta(handle.frame).queued(),
            old(self).frames_spec().frame(handle.frame).token is None,
            slot_is_owned(tok, old(self).instance_id(), handle.slot@.loc),
            write_admitted(slot_frontier(tok), old(self).citations()),
        ensures
            final(self).well_formed(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().same_layout(&old(self).frames_spec()),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            final(self).frames_spec().preserves_initializing(
                &old(self).frames_spec(),
                Some(handle.frame),
            ),
            final(self).frames_spec().meta(handle.frame).state == STATE_EMPTY
                && final(self).frames_spec().meta(handle.frame).queued(),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
    {
        let ghost v = self.kernel_view();
        self.frames.abort_checked_out_write(handle.frame, handle.tier, Tracked(tok), Ghost(v));
        proof {
            Self::lemma_same_directory_preserves_state(
                &self.catalog,
                &old(self).frames,
                &self.frames,
                v,
                v,
            );
        }
    }

    /// Park a checked-out initializing frame back into `FrameTable` with its
    /// write ticket so async completion can later call `publish_parked_write` or
    /// `abort_parked_write`.
    pub fn park_write(
        &mut self,
        handle: WriteHandle,
        Tracked(tok): Tracked<SlotToken>,
        writer_ticket: Ticket,
    )
        requires
            old(self).well_formed(),
            handle.frame.0 < old(self).frames_spec().metas_spec().len(),
            old(self).frames_spec().meta(handle.frame).state == STATE_INITIALIZING,
            !old(self).frames_spec().meta(handle.frame).queued(),
            old(self).frames_spec().frame(handle.frame).token is None,
            old(self).frames_spec().frame(handle.frame).slot == handle.slot@,
            old(self).timelines_spec().issued(
                writer_ticket.timeline_id(),
                writer_ticket.sequence(),
            ),
            writer_ticket != Ticket::NONE,
            slot_is_owned(tok, old(self).instance_id(), handle.slot@.loc),
            slot_frontier(tok).readers.subset_of(old(self).citations()),
            slot_frontier(tok).last_writer matches Some(w) ==> old(self).citations().contains(w)
                || old(self).timelines_spec().ticket_covers(writer_ticket, w),
        ensures
            final(self).well_formed(),
            final(self).frames_spec().preserves_initializing(
                &old(self).frames_spec(),
                Some(handle.frame),
            ),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            final(self).frames_spec().meta(handle.frame).state == STATE_INITIALIZING
                && !final(self).frames_spec().meta(handle.frame).queued(),
            final(self).frames_spec().meta(handle.frame).last_write_ticket == writer_ticket,
            final(self).frames_spec().frame(handle.frame).tier == old(self).frames_spec().frame(
                handle.frame,
            ).tier,
            final(self).frames_spec().frame(handle.frame).slot == old(self).frames_spec().frame(
                handle.frame,
            ).slot,
            final(self).frames_spec().frame(handle.frame).bound_key == old(
                self,
            ).frames_spec().frame(handle.frame).bound_key,
            final(self).frames_spec().frame(handle.frame).bound_version == old(
                self,
            ).frames_spec().frame(handle.frame).bound_version,
            final(self).frames_spec().frame(handle.frame).token == Some(tok),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
    {
        let ghost v = self.kernel_view();
        self.frames.park_initializing_write(handle.frame, writer_ticket, Tracked(tok), Ghost(v));
        proof {
            Self::lemma_same_directory_preserves_state(
                &self.catalog,
                &old(self).frames,
                &self.frames,
                v,
                v,
            );
        }
    }

    pub fn publish_parked_write(
        &mut self,
        f: FrameId,
        writer_ticket: Ticket,
        Ghost(cert): Ghost<ValueCertificate>,
    )
        requires
            old(self).well_formed(),
            f.0 < old(self).frames_spec().metas_spec().len(),
            old(self).frames_spec().meta(f).state == STATE_INITIALIZING,
            !old(self).frames_spec().meta(f).queued(),
            old(self).frames_spec().frame(f).completed_writes(cert),
            old(self).frames_spec().versions_spec()@.contains_key(
                old(self).frames_spec().frame(f).bound_version.unwrap(),
            ) ==> old(self).frames_spec().versions_spec()@[old(self).frames_spec().frame(
                f,
            ).bound_version.unwrap()] == cert.bytes,
            old(self).frames_spec().frame(f).bound_version.unwrap().origin_node != old(
                self,
            ).node_id_spec() || old(self).frames_spec().frame(f).bound_version.unwrap().seq < old(
                self,
            ).next_version_seq_spec() || old(self).frames_spec().frame(f).bound_version.unwrap().seq
                >= old(self).version_seq_limit_spec(),
            cert.slot == old(self).frames_spec().frame(f).slot,
            cert.bytes.len() == cert.slot.slot_len,
            old(self).timelines_spec().issued(
                writer_ticket.timeline_id(),
                writer_ticket.sequence(),
            ),
            writer_ticket != Ticket::NONE,
            cert.writer == old(self).timelines_spec().events_spec()@[(
                writer_ticket.timeline_id(),
                writer_ticket.sequence(),
            )],
            replica_valid(old(self).ledger_spec()@, old(self).node(), cert),
            old(self).citations().contains(cert.writer),
        ensures
            final(self).well_formed(),
            old(self).spec_spec()@.versions_monotonic(final(self).spec_spec()@),
            final(self).spec_spec()@.versions == old(self).spec_spec()@.versions.insert(
                old(self).frames_spec().frame(f).bound_version.unwrap(),
                cert.bytes,
            ),
            final(self).spec_spec()@.catalog == old(self).spec_spec()@.catalog.insert(
                old(self).frames_spec().frame(f).bound_key.unwrap(),
                old(self).frames_spec().frame(f).bound_version.unwrap(),
            ),
            final(self).frames_spec().meta(f).state == STATE_PUBLISHED,
            final(self).frames_spec().frame(f).cert == Some(cert),
            final(self).frames_spec().same_layout(&old(self).frames_spec()),
            final(self).frames_spec().preserves_initializing(&old(self).frames_spec(), Some(f)),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            final(self).catalog_spec().slot(
                old(self).frames_spec().frame(f).bound_key.unwrap(),
                old(self).frames_spec().frame(f).tier.index() as int,
            ) == Some(f),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
    {
        let ghost v = self.kernel_view();
        let ghost bound_key = self.frames.frame(f).bound_key.unwrap();
        let ghost bound_ver = self.frames.frame(f).bound_version.unwrap();
        proof {
            assert(self.frames.valid_frame(f, v));
        }
        self.catalog.publish_frame(&mut self.frames, f, writer_ticket, Ghost(cert), Ghost(v));
        proof {
            self.spec = Ghost(Self::service(&self.frames, &self.catalog));
            self.preserve_after_publish(*old(self), f, bound_key, bound_ver, cert, v);
            assert(self.frames.valid_frame(f, v));
            assert(self.frames.meta(f).active_fenced_leases == old(self).frames.meta(
                f,
            ).active_fenced_leases);
        }
    }

    pub fn abort_parked_write(&mut self, f: FrameId, tier: TierId)
        requires
            old(self).well_formed(),
            f.0 < old(self).frames_spec().metas_spec().len(),
            old(self).frames_spec().meta(f).state == STATE_INITIALIZING,
            old(self).frames_spec().frame(f).tier == tier,
            !old(self).frames_spec().meta(f).queued(),
            old(self).frames_spec().frame(f).writable(
                old(self).instance_id(),
                old(self).node(),
                &old(self).ledger_spec()@,
                ISet::empty(),
            ),
        ensures
            final(self).well_formed(),
            final(self).spec_spec() == old(self).spec_spec(),
            final(self).frames_spec().same_directory(&old(self).frames_spec()),
            final(self).frames_spec().same_other_pins(&old(self).frames_spec(), None),
            final(self).frames_spec().preserves_fenced_leases(&old(self).frames_spec()),
            final(self).frames_spec().preserves_initializing(&old(self).frames_spec(), Some(f)),
            final(self).frames_spec().meta(f).state == STATE_EMPTY
                && final(self).frames_spec().meta(f).queued(),
            final(self).node_id_spec() == old(self).node_id_spec(),
            final(self).tiers_spec() == old(self).tiers_spec(),
            final(self).timelines_spec() == old(self).timelines_spec(),
            final(self).catalog_spec() == old(self).catalog_spec(),
            final(self).ledger_spec() == old(self).ledger_spec(),
            final(self).version_seq_start_spec() == old(self).version_seq_start_spec(),
            final(self).next_version_seq_spec() == old(self).next_version_seq_spec(),
            final(self).version_seq_limit_spec() == old(self).version_seq_limit_spec(),
            final(self).active_leases_spec() == old(self).active_leases_spec(),
            final(self).free_lease_slots_spec() == old(self).free_lease_slots_spec(),
            final(self).lease_generation_spec() == old(self).lease_generation_spec(),
            final(self).version_registry_spec() == old(self).version_registry_spec(),
    {
        let ghost v = self.kernel_view();
        self.frames.discard_observed_write(f, tier, Ghost(v));
        proof {
            Self::lemma_same_directory_preserves_state(
                &self.catalog,
                &old(self).frames,
                &self.frames,
                v,
                v,
            );
        }
    }

    proof fn preserve_after_publish(
        &self,
        before: Self,
        f: FrameId,
        bound_key: ObjectKey,
        bound_ver: VersionId,
        cert: ValueCertificate,
        v: KernelView,
    )
        requires
            before.well_formed(),
            v == before.kernel_view(),
            f.0 < before.frames.metas.len(),
            before.frames.meta(f).state == STATE_INITIALIZING,
            before.frames.frame(f).bound_key == Some(bound_key),
            before.frames.frame(f).bound_version == Some(bound_ver),
            bound_ver.origin_node != before.node_id || bound_ver.seq < before.next_version_seq
                || bound_ver.seq >= before.version_seq_limit,
            before.frames.versions_spec()@.contains_key(bound_ver)
                ==> before.frames.versions_spec()@[bound_ver] == cert.bytes,
            cert.bytes.len() == before.frames.tier_frame_size(before.frames.frame(f).tier),
            replica_valid(before.ledger@, before.node(), cert),
            before.citations().contains(cert.writer),
            self.node_id == before.node_id,
            self.tiers == before.tiers,
            self.timelines == before.timelines,
            self.ledger == before.ledger,
            self.version_seq_start == before.version_seq_start,
            self.next_version_seq == before.next_version_seq,
            self.version_seq_limit == before.version_seq_limit,
            self.active_leases == before.active_leases,
            self.free_lease_slots == before.free_lease_slots,
            self.lease_generation == before.lease_generation,
            self.version_registry == before.version_registry,
            self.spec@ == Self::service(&self.frames, &self.catalog),
            self.frames.consistent(v),
            self.catalog.well_formed(&self.frames),
            self.frames.num_tiers == before.frames.num_tiers,
            self.frames.frame_size == before.frames.frame_size,
            self.frames.tier_frame_sizes == before.frames.tier_frame_sizes,
            self.frames.metas.len() == before.frames.metas.len(),
            self.frames.versions_spec()@ == before.frames.versions_spec()@.insert(
                bound_ver,
                cert.bytes,
            ),
            self.frames.meta(f).state == STATE_PUBLISHED,
            self.frames.frame(f).cert == Some(cert),
            self.frames.frame(f).bound_version == Some(bound_ver),
            self.catalog.view().contains_key(bound_key),
            self.catalog.view()[bound_key].version == bound_ver,
            forall|other: ObjectKey|
                other != bound_key ==> #[trigger] self.catalog.view().contains_key(other)
                    == before.catalog.view().contains_key(other) && (
                before.catalog.view().contains_key(other) ==> self.catalog.view()[other]
                    == before.catalog.view()[other]),
            forall|g: FrameId|
                g != f && g.0 < before.frames.metas.len() ==> (#[trigger] self.frames.frame(g))
                    == before.frames.frame(g) && (self.frames.published(g).is_some()
                    ==> self.frames.published(g) == before.frames.published(g)),
        ensures
            self.well_formed(),
            before.spec@.versions_monotonic(self.spec@),
            self.spec@.versions == before.spec@.versions.insert(bound_ver, cert.bytes),
            self.spec@.catalog == before.spec@.catalog.insert(bound_key, bound_ver),
    {
        assert(before.frames.valid_frame(f, v));
        ServiceSpec::insert_version(
            self.frames.frame_size as nat,
            before.frames.versions_spec()@,
            bound_ver,
            cert.bytes,
        );
        Self::lemma_service_well_formed(&self.frames, &self.catalog, v);
        assert(self.spec@.catalog =~= before.spec@.catalog.insert(bound_key, bound_ver));
        assert(before.spec@.versions.submap_of(self.spec@.versions));
        assert forall|g: FrameId|
            g.0 < self.frames.metas.len() && (#[trigger] self.frames.meta(g)).state
                == STATE_PUBLISHED implies {
            let fg = self.frames.frame(g);
            fg.cert matches Some(c) && {
                &&& replica_valid(v.ledger, v.node, c)
                &&& event_succeeded(v.ledger, v.node, c.writer)
                &&& v.ledger.citations(v.node).contains(c.writer)
                &&& fg.bound_version matches Some(ver)
                &&& self.frames.versions_spec()@.contains_key(ver)
                &&& self.frames.versions_spec()@[ver] == c.bytes
            }
        } by {
            if g != f {
                assert(self.frames.published(g) == before.frames.published(g));
                assert(before.frames.meta(g).state == STATE_PUBLISHED);
                assert(before.frames.valid_frame(g, v));
                let ver = self.frames.frame(g).bound_version.unwrap();
                assert(before.frames.versions_spec()@.contains_key(ver));
                assert(self.frames.versions_spec()@[ver] == before.frames.versions_spec()@[ver]);
            }
        }
        assert forall|s: int|
            0 <= s < self.active_leases.len() implies match #[trigger] self.active_leases[s] {
            None => self.free_lease_slots@.contains(s as u32),
            Some(lease) => {
                &&& !self.free_lease_slots@.contains(s as u32)
                &&& lease.handle.slot as int == s
                &&& 1 <= lease.handle.generation <= self.lease_generation
                &&& lease.handle.frame.0 < self.frames.metas.len()
                &&& self.frames.frame(lease.handle.frame).local_shares.contains_key(lease.share@)
            },
        } by {
            if let Some(lease) = self.active_leases[s] {
                if lease.handle.frame == f {
                    assert(before.frames.frame(f).local_shares.len() == 0);
                    assert(!before.frames.frame(f).local_shares.contains_key(lease.share@));
                }
            }
        }
    }
}

} // verus!
